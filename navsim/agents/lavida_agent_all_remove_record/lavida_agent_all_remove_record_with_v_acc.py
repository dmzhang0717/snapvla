"""
NOTE: A straight-line constant-velocity fallback trajectory is returned on
decoding/inference failure to keep the evaluation running. It does NOT
affect PDMS scoring: the sample is marked valid=False and is excluded from
pdm_score, serving only as a minimal safeguard against crashes.
"""
import re
import time
from typing import Any, Dict, List, Optional
import torch
import numpy as np
from PIL import Image
import copy, os, math
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.agents.origin.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, SensorConfig, Trajectory
from navsim.planning.training.abstract_feature_target_builder import AbstractFeatureBuilder

from llava.model.builder import load_pretrained_model
from llava.mm_utils import process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates

DRIVING_COMMAND_MAP = {
    (1, 0, 0, 0): "left",
    (0, 1, 0, 0): "go straight",
    (0, 0, 1, 0): "right",
    (0, 0, 0, 1): "unknown",
}


MAX_XY = 100.0
MAX_HEADING = math.pi


def _sanitize_poses(poses: np.ndarray, num_poses: int, fallback_speed: float) -> np.ndarray:
    fallback = np.array(
        [[fallback_speed * 0.5 * (i + 1), 0.0, 0.0] for i in range(num_poses)],
        dtype=np.float64,
    )

    if poses is None:
        return fallback

    poses = np.asarray(poses, dtype=np.float64)


    if poses.ndim != 2 or poses.shape[0] < num_poses or poses.shape[1] < 3:
        return fallback

    poses = poses[:num_poses, :3]


    if not np.all(np.isfinite(poses)):
        return fallback


    if np.any(np.abs(poses[:, 0]) > MAX_XY) or np.any(np.abs(poses[:, 1]) > MAX_XY):
        return fallback
    if np.any(np.abs(poses[:, 2]) > MAX_HEADING):

        poses[:, 2] = np.clip(poses[:, 2], -MAX_HEADING, MAX_HEADING)

    return poses


class LaVidaFeatureBuilder(AbstractFeatureBuilder):

    def get_unique_name(self) -> str:
        return "lavida_feature"

    def compute_features(self, agent_input: AgentInput) -> Dict[str, Any]:
        ego_status = agent_input.ego_statuses[-1]
        velocity = np.linalg.norm(ego_status.ego_velocity)
        command = tuple(ego_status.driving_command)
        cmd_text = DRIVING_COMMAND_MAP.get(command, "unknown")

        cameras = agent_input.cameras[-1]

        cam_arrays = [
            Image.fromarray(cameras.cam_f0.image.astype(np.uint8))
        ]

        history_trajectory = []
        for es in agent_input.ego_statuses:
            history_trajectory.append({
                "x": round(float(es.ego_pose[0]), 2),
                "y": round(float(es.ego_pose[1]), 2),
                "heading": round(float(es.ego_pose[2]), 2),
                "vx": float(es.ego_velocity[0]),
                "vy": float(es.ego_velocity[1]),
                "ax": float(es.ego_acceleration[0]),
                "ay": float(es.ego_acceleration[1]),
            })
        assert len(history_trajectory) == 4, (
            f"expected 4 history frames (t-1.5s, t-1.0s, t-0.5s, t+0.0s), "
            f"got {len(history_trajectory)}"
        )

        return {
            "cam_arrays": cam_arrays,
            "speed": torch.tensor(velocity),
            "cmd_text": cmd_text,
            "history_trajectory": history_trajectory,
            "current_velocity": ego_status.ego_velocity,
            "current_acceleration": ego_status.ego_acceleration,
        }


class LaVidaAgent(AbstractAgent):

    def __init__(
        self,
        pretrained: str = "lavida-ckpts/lavida-llada-hd",
        trajectory_sampling: TrajectorySampling = TrajectorySampling(
            time_horizon=4, interval_length=0.5
        ),
        max_new_tokens=192,
        block_length=16,
        step_ratio=1.0,

    ):
        super().__init__(trajectory_sampling)
        self._pretrained = pretrained
        self._tokenizer = None
        self._model = None
        self._image_processor = None
        self.max_new_tokens=max_new_tokens
        self.block_length=block_length
        self.step_ratio=step_ratio


    def name(self) -> str:
        return "LaVidaAgent"

    def initialize(self) -> None:
        import os
        os.environ["ALWASY_DO_2DPOOL"] = "1"
        os.environ["SELECT_ONE_INDEX"] = "1"
        os.environ["DEBUG_FIX_PADDIN"] = "1"

        vision_kwargs = dict(
            mm_vision_tower="google/siglip-so400m-patch14-384",
            mm_resampler_type=None,
            mm_projector_type='mlp2x_gelu',
            mm_hidden_size=1152,
            use_mm_proj=True,
        )

        self._tokenizer, self._model, self._image_processor, _ = load_pretrained_model(
            self._pretrained, None, "llava_llada",
            device_map="cuda:0",
            vision_kwargs=vision_kwargs,
            torch_dtype='bfloat16',
        )


        self._model.eval()
        self._model.tie_weights()
        self._model.to(torch.bfloat16)


    def get_sensor_config(self) -> SensorConfig:
        return SensorConfig(
            cam_f0=[3],
            cam_l0=False,
            cam_l1=False,
            cam_l2=False,
            cam_r0=False,
            cam_r1=False,
            cam_r2=False,
            cam_b0=False,
            lidar_pc=False,
        )

    def get_feature_builders(self) -> List[AbstractFeatureBuilder]:
        return [LaVidaFeatureBuilder()]

    def compute_trajectory(self, agent_input: "AgentInput", scene=None):
        """
        Returns (trajectory, valid, raw_response): sanitized trajectory (fallback if
        valid is False), parse/validity flag, and raw model output for debugging.
        """
        features = {}
        for builder in self.get_feature_builders():
            features.update(builder.compute_features(agent_input))

        with torch.no_grad():
            predictions, valid, raw_response = self.forward(features)

        poses_tensor = predictions["trajectory"].squeeze(0).cpu().numpy()
        speed = features["speed"].item() if torch.is_tensor(features["speed"]) else features["speed"]
        fallback_speed = max(speed, 0.5)


        raw_for_compare = (
            poses_tensor[:8, :3].copy()
            if poses_tensor.ndim == 2 and poses_tensor.shape[0] >= 8 and poses_tensor.shape[1] >= 3
            else None
        )

        poses_clean = _sanitize_poses(
            poses_tensor,
            num_poses=8,
            fallback_speed=fallback_speed,
        )


        if valid:
            if raw_for_compare is None:
                valid = False
            elif not np.allclose(poses_clean, raw_for_compare, atol=1e-6, equal_nan=False):
                valid = False

        return Trajectory(poses_clean), valid, raw_response


    def tokens_to_trajectory_string(self, token_string: str,
                                pos_range: float = 100.0,
                                heading_range: float = 1.7,
                                pos_resolution: float = 0.05,
                                heading_resolution: float = 0.01,
                                x_bins: int = 4000,
                                y_bins: int = 4000,
                                h_bins: int = 341) -> Optional[str]:
        """
        Parse compact token string into [PT, (x,y,h), ...] format
        """

        pattern = r'([xyh])_(\d{4})'
        matches = re.findall(pattern, token_string)

        if len(matches) == 0 or len(matches) % 3 != 0:
            return None


        poses = []
        for i in range(0, len(matches), 3):
            x_match = matches[i]
            y_match = matches[i+1]
            h_match = matches[i+2]


            if x_match[0] != 'x' or y_match[0] != 'y' or h_match[0] != 'h':
                return None


            x_idx = int(x_match[1])
            y_idx = int(y_match[1])
            h_idx = int(h_match[1])


            x_idx = max(0, min(x_idx, x_bins - 1))
            y_idx = max(0, min(y_idx, y_bins - 1))
            h_idx = max(0, min(h_idx, h_bins - 1))


            x = x_idx * pos_resolution - pos_range
            y = y_idx * pos_resolution - pos_range
            h = h_idx * heading_resolution - heading_range

            poses.append((x, y, h))


        pose_strs = [f"({x:+.2f}, {y:+.2f}, {h:+.2f})" for x, y, h in poses]
        result = "[PT, " + ", ".join(pose_strs) + "]"

        return result


    def maybe_convert_tokens_to_trajectory(self,response: str,
                                        pos_range: float = 100.0,
                                        heading_range: float = 1.7,
                                        pos_resolution: float = 0.05,
                                        heading_resolution: float = 0.01,
                                        x_bins: int = 4000,
                                        y_bins: int = 4000,
                                        h_bins: int = 341) -> str:
        """
        Convert compact-token response; return [PT, ...] or plain text as-is.
        """

        if '[PT,' in response:
            return response


        if re.search(r'x_\d{4}.*y_\d{4}.*h_\d{4}', response):
            converted = self.tokens_to_trajectory_string(
                response,
                pos_range=pos_range,
                heading_range=heading_range,
                pos_resolution=pos_resolution,
                heading_resolution=heading_resolution,
                x_bins=x_bins,
                y_bins=y_bins,
                h_bins=h_bins
            )
            if converted is not None:
                return converted


        return response


    def forward(self, features: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        cam_arrays = features['cam_arrays']
        # print(type(cam_arrays))
        speed = features["speed"].item() if torch.is_tensor(features["speed"]) else features["speed"]
        cmd_text = features["cmd_text"]
        image_tensors = process_images(cam_arrays, self._image_processor, self._model.config)
        image_tensors = [t.to(dtype=torch.bfloat16, device="cuda") for t in image_tensors]
        history_trajectory = features["history_trajectory"]

        def _fmt(n):
            return f"{n:.2f}"

        trajectory_config = {
            'pos_range': 100.0,
            'heading_range': 1.7,
            'pos_resolution': 0.05,
            'heading_resolution': 0.01,
            'x_bins': 4000,
            'y_bins': 4000,
            'h_bins': 341,
        }


        def _fmt_token(value, axis):
            if axis in ['x', 'y']:
                total_bins = trajectory_config['x_bins'] if axis == 'x' else trajectory_config['y_bins']
                resolution = trajectory_config['pos_resolution']
                range_val = trajectory_config['pos_range']
            else:  # 'h'
                total_bins = trajectory_config['h_bins']
                resolution = trajectory_config['heading_resolution']
                range_val = trajectory_config['heading_range']

            idx = int(round((value + range_val) / resolution))
            idx = max(0, min(idx, total_bins - 1))
            return f"{axis}_{idx:04d}"

        time_labels = ["t-1.5s", "t-1.0s", "t-0.5s", "t+0.0s (current)"]
        history_parts = []
        for i, t in enumerate(history_trajectory):
            x_tok = _fmt_token(t['x'], 'x')
            y_tok = _fmt_token(t['y'], 'y')
            h_tok = _fmt_token(t['heading'], 'h')
            history_parts.append(
                #f"   - t-{3-i}: [{_fmt(t['x'])}, {_fmt(t['y'])}, {_fmt(t['heading'])}], "
                f"  * {time_labels[i]}: {x_tok}{y_tok}{h_tok}, "
                f"Acceleration: X {_fmt(t.get('ax', 0.0))}, Y {_fmt(t.get('ay', 0.0))} m/s^2, "
                f"Velocity: X {_fmt(t.get('vx', 0.0))}, Y {_fmt(t.get('vy', 0.0))} m/s"
            )
        history_str = "\n".join(history_parts)
        system_message = (
            "You are a vehicle trajectory prediction model for autonomous driving. "
            "Your task is to predict the ego vehicle's 4-second trajectory based on "
            "the following inputs: image from front camera, ego vehicle states "
            "(position), and discrete navigation commands. The input provides a 1.5-second "
            "history, and your output should ensure a safe trajectory for the next 4 seconds. "
            "Your predictions must adhere to the following metrics:\n"
            "1. **No at-fault Collisions (NC)**: Avoid collisions with other objects/vehicles.\n"
            "2. **Drivable Area Compliance (DAC)**: Stay within the drivable area.\n"
            "3. **Time to Collision (TTC)**: Maintain a safe distance from other vehicles.\n"
            "4. **Ego Progress (EP)**: Ensure the ego vehicle moves forward without being stuck.\n"
            "5. **Comfort (C)**: Avoid sharp turns and sudden decelerations.\n"
            "6. **Driving Direction Compliance (DDC)**: Align with the intended driving direction.\n"
            "For evaluation, use the **PDM Score**, which combines these metrics: "
            "**PDM Score** = NC * DAC * (5*TTC + 5*EP + 2*C + 0*DDC) / 12.\n"
            "Your predictions will be evaluated through a non-reactive 4-second simulation "
            "with an LQR controller and background actors following their recorded trajectories. "
            "The better your predictions, the higher your score.\n"
        )

        question = (
            f"{DEFAULT_IMAGE_TOKEN}\n"
            f"{system_message}"
            f"As an autonomous driving system, predict the vehicle's trajectory based on:\n"
            f"1. Visual perception from front camera view\n"
            f"2. Historical motion context: vehicle states recorded over the past 1.5 seconds "
            f"(every 0.5 seconds), containing the ego vehicle's x and y coordinates in the BEV frame.\n"
            f"   - x positive direction: forward\n"
            f"   - y positive direction: left\n"
            f"   Data format is x_XXXXy_YYYYh_HHHH:\n"
            f"{history_str}\n"
            f"3. Active navigation command: [{cmd_text.lower()}]\n"
            f"Output requirements:\n"
            f"- Predict 8 future trajectory points\n"
            f"- Each point format: x_XXXXy_YYYYh_HHHH compact tokens\n"
            f"- The trajectory spans 4 seconds with a time interval of 0.5 seconds between consecutive points"
            f"- Output compact token sequence\n"
        )
        #print(question)
        conv = copy.deepcopy(conv_templates["llada"])
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        #print(prompt)

        input_ids = tokenizer_image_token(
            prompt, self._tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to("cuda")

        image_sizes = [img.size for img in cam_arrays]
        response = ''
        timing_enabled = os.environ.get(
            "LAVIDA_GENERATION_TIMING_PRINT", "0"
        ).lower() in {"1", "true", "yes"}
        skip_unused_kv_forward = os.environ.get(
            "LAVIDA_SKIP_UNUSED_KV_FORWARD", "1"
        ).lower() in {"1", "true", "yes"}
        try:
            with torch.no_grad():
                if timing_enabled:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                result = self._model.generate(
                    input_ids,
                    images=image_tensors,
                    image_sizes=image_sizes,
                    do_sample=False,
                    temperature=0,
                    max_new_tokens=25,
                    block_length=25,
                    step_ratio=self.step_ratio,
                    #step_per_block=1,
                    tokenizer=self._tokenizer,
                    #prefix_lm=True,
                    prefix_lm=False,
                    verbose=False,
                    skip_unused_kv_forward=skip_unused_kv_forward,
                )
                cont = result[0] if isinstance(result, tuple) else result
                if timing_enabled:
                    torch.cuda.synchronize()
                    generate_time_ms = (time.perf_counter() - t0) * 1000.0
                    print(
                        f"[TIMING] vlm_generate_total={generate_time_ms:.2f}ms | "
                        f"skip_kv={skip_unused_kv_forward}",
                        flush=True,
                    )
            response = self._tokenizer.batch_decode(cont, skip_special_tokens=True)[0]
            response = self.maybe_convert_tokens_to_trajectory(
                response,
                pos_range=100.0,
                heading_range=1.7,
                pos_resolution=0.05,
                heading_resolution=0.01,
                x_bins=4000,
                y_bins=4000,
                h_bins=341
            )
        except Exception as e:
            response = f'<INFERENCE_EXCEPTION>: {e}'
            print(f"⚠ Model inference failed: {e}, using fallback trajectory")
            preds, valid = self._fallback_trajectory(speed)
            return preds, valid, response


        poses, valid = self._parse_trajectory(response, speed)
        return {"trajectory": poses.unsqueeze(0)}, valid, response

    def _parse_trajectory(self, response: str, speed: float):
        import re
        num_poses = 8
        fallback_speed = max(speed, 0.5)

        fallback_poses = torch.tensor(
            [[fallback_speed * 0.5 * (i + 1), 0.0, 0.0] for i in range(num_poses)],
            dtype=torch.float32,
        )

        try:
            text = response.strip()

            pt_match = re.search(r'\[PT,\s*(.+?)\]', text, re.DOTALL)
            if not pt_match:
                return fallback_poses, False

            coord_matches = re.findall(
                r'\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)',
                pt_match.group(1)
            )
            if len(coord_matches) < num_poses:
                return fallback_poses, False

            poses_list = [[float(x), float(y), float(h)]
                        for x, y, h in coord_matches[:num_poses]]

            if not all(math.isfinite(v) for p in poses_list for v in p):
                return fallback_poses, False

            return torch.tensor(poses_list, dtype=torch.float32), True

        except Exception:
            return fallback_poses, False

    def _fallback_trajectory(self, speed: float) -> Dict[str, torch.Tensor]:
        num_poses = 8
        s = max(speed, 0.5)
        poses = torch.tensor(
            [[s * 0.5 * (i + 1), 0.0, 0.0] for i in range(num_poses)],
            dtype=torch.float32,
        )
        return {"trajectory": poses.unsqueeze(0)}, False
