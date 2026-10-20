"""Portable evaluation launcher.

Required environment:
  OPENSCENE_DATA_ROOT  Dataset root containing sensor_blobs/, metric caches and map/
  EVAL_CHECKPOINT      Checkpoint for task_vlm

Optional environment:
  NAVSIM_EXP_ROOT          Output root; defaults to ``<repo>/outputs``
  EVAL_PYTHON              Python executable; defaults to the current interpreter
  AE_EVAL_CHECKPOINT       AE checkpoint for task_ae
  AE_EVAL_VLM_CHECKPOINT   Frozen VLM checkpoint for task_ae
"""

from __future__ import annotations

import os
import os.path as osp
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(
    os.environ.get("LAVIDA_EVAL_CONFIG", REPO_ROOT / "eval_launcher" / "config.yaml")
).expanduser()


def configure_environment() -> None:
    pythonpath = [item for item in os.environ.get("PYTHONPATH", "").split(os.pathsep) if item]
    if str(REPO_ROOT) not in pythonpath:
        os.environ["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), *pythonpath])
    os.environ.setdefault("NAVSIM_EXP_ROOT", str(REPO_ROOT / "outputs"))
    os.environ.setdefault("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0")
    data_root = os.environ.get("OPENSCENE_DATA_ROOT")
    if not data_root:
        raise RuntimeError(
            "OPENSCENE_DATA_ROOT is required and must point to the dataset root"
        )
    os.environ.setdefault("NUPLAN_MAPS_ROOT", str(Path(data_root) / "map"))


def _expand(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, str):
        return os.path.expanduser(os.path.expandvars(value))
    return value


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return _expand(yaml.safe_load(handle))


def apply_ae_env_overrides(cfg: dict) -> None:
    task = next((item for item in cfg.get("tasks", []) if item.get("name") == "task_ae"), None)
    if task is None:
        return
    checkpoint = os.environ.get("AE_EVAL_CHECKPOINT")
    if checkpoint:
        task["pretrain_ckpt_path"] = checkpoint
    vlm_checkpoint = os.environ.get("AE_EVAL_VLM_CHECKPOINT")
    if vlm_checkpoint:
        task.setdefault("extra_overrides", {})["agent.vlm_path"] = vlm_checkpoint
    overrides = task.setdefault("extra_overrides", {})
    for env_name, key, caster in (
        ("AE_EVAL_NUM_STEPS", "agent.ae_num_steps", int),
        ("AE_EVAL_CONDITION_MODE", "agent.condition_mode", str),
        ("AE_EVAL_SEED", "agent.ae_seed", int),
        ("AE_EVAL_TRAJECTORY_DECODE_MODE", "agent.trajectory_decode_mode", str),
    ):
        value = os.environ.get(env_name)
        if value:
            overrides[key] = caster(value)
    if os.environ.get("AE_EVAL_SUFFIX"):
        task["other_suffix"] = os.environ["AE_EVAL_SUFFIX"]
    if os.environ.get("AE_EVAL_MAX_SCENES"):
        task["max_scenes"] = int(os.environ["AE_EVAL_MAX_SCENES"])


def apply_eval_env_overrides(cfg: dict, task_name: str) -> None:
    task = next((item for item in cfg.get("tasks", []) if item.get("name") == task_name), None)
    if task is None:
        return
    if os.environ.get("EVAL_CHECKPOINT"):
        task["pretrain_ckpt_path"] = os.environ["EVAL_CHECKPOINT"]
    if os.environ.get("EVAL_DATASET"):
        task["dataset"] = os.environ["EVAL_DATASET"]
    if os.environ.get("EVAL_MAX_SCENES"):
        task["max_scenes"] = int(os.environ["EVAL_MAX_SCENES"])
    if os.environ.get("EVAL_SUFFIX"):
        task["other_suffix"] = os.environ["EVAL_SUFFIX"]
    defaults = cfg.setdefault("defaults", {})
    for env_name, key in (
        ("EVAL_METRIC_CACHE_PATH", "metric_cache_path"),
        ("EVAL_SENSOR_BLOBS_PATH", "sensor_blobs_path"),
    ):
        if os.environ.get(env_name):
            defaults[key] = os.environ[env_name]


def save_config(config: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def _resolve_repo_path(value: str) -> str:
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else REPO_ROOT / path)


def build_experiment_name(cfg: dict, task: dict) -> str:
    checkpoint = osp.normpath(task["pretrain_ckpt_path"])
    leaf_dir = osp.basename(checkpoint)
    if leaf_dir.startswith("checkpoint-"):
        checkpoint_id = leaf_dir.split("-", 1)[1]
        model_name = osp.basename(osp.dirname(checkpoint))
    else:
        checkpoint_id = "final"
        model_name = leaf_dir
    leaf = f"new_result/{task['dataset']}/{model_name}/ckpt_{checkpoint_id}_{task['agent']}"
    if task.get("just_test"):
        leaf = leaf.replace("new_result", "just_test", 1)
    return leaf + task.get("other_suffix", "")


def validate_task(cfg: dict, task: dict) -> None:
    for key, label in (("script", "script"), ("dataset", "dataset"), ("agent", "agent")):
        if task[key] not in cfg[key + "s"]:
            raise ValueError(f"[{task['name']}] unknown {label}: {task[key]}")
    checkpoint = task.get("pretrain_ckpt_path")
    if not checkpoint:
        env_name = "AE_EVAL_CHECKPOINT" if task["name"] == "task_ae" else "EVAL_CHECKPOINT"
        raise ValueError(f"[{task['name']}] set {env_name} to the model checkpoint")
    if not osp.exists(checkpoint):
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint}")
    if task["name"] == "task_ae":
        vlm_checkpoint = (task.get("extra_overrides") or {}).get("agent.vlm_path")
        if not vlm_checkpoint:
            raise ValueError(
                "[task_ae] set AE_EVAL_VLM_CHECKPOINT to the frozen VLM checkpoint"
            )


def _hydra_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def build_command(cfg: dict, task: dict):
    validate_task(cfg, task)
    defaults = cfg["defaults"]
    experiment_name = build_experiment_name(cfg, task)
    snapshot = Path(os.environ["NAVSIM_EXP_ROOT"]) / experiment_name / "eval_config.yaml"
    save_config(cfg, snapshot)

    env = os.environ.copy()
    if defaults.get("cuda_visible_devices") is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(defaults["cuda_visible_devices"])
    env["RAY_DEDUP_LOGS"] = str(defaults.get("ray_dedup_logs", "1"))

    script_path = _resolve_repo_path(cfg["scripts"][task["script"]])
    overrides = [
        f"sensor_blobs_path={defaults['sensor_blobs_path']}",
        f"agent={cfg['agents'][task['agent']]}",
        f"agent.pretrained={task['pretrain_ckpt_path']}",
        f"agent.max_new_tokens={_hydra_value(task.get('max_new_tokens'))}",
        f"agent.block_length={_hydra_value(task.get('block_length'))}",
        f"agent.step_ratio={_hydra_value(task.get('step_ratio'))}",
        f"train_test_split={cfg['datasets'][task['dataset']]}",
        f"train_test_split.scene_filter.max_scenes={_hydra_value(task.get('max_scenes'))}",
        f"experiment_name={experiment_name}",
        f"metric_cache_path={defaults['metric_cache_path']}",
        f"worker={defaults['worker']}",
    ]
    for key, value in (task.get("extra_overrides") or {}).items():
        overrides.append(f"{key}={value}")

    python_bin = os.environ.get("EVAL_PYTHON") or defaults.get("python_bin") or sys.executable
    return env, [str(python_bin), script_path, *overrides], experiment_name


def pretty_print_cmd(env_extra: dict, cmd: list) -> str:
    parts = [f"{key}={value}" for key, value in env_extra.items()]
    parts.extend(cmd)
    return " \\\n    ".join(parts)


def run_task(cfg: dict, task: dict) -> int:
    env, cmd, experiment_name = build_command(cfg, task)
    print("=" * 80)
    print(f"Task        : {task['name']}")
    print(f"Experiment  : {experiment_name}")
    print(f"Command     :\n{pretty_print_cmd({'CUDA_VISIBLE_DEVICES': env.get('CUDA_VISIBLE_DEVICES', ''), 'RAY_DEDUP_LOGS': env['RAY_DEDUP_LOGS']}, cmd)}")
    print("=" * 80)
    if task.get("dry_run") or os.environ.get("EVAL_DRY_RUN") == "1":
        return 0
    return subprocess.run(cmd, cwd=REPO_ROOT, env=env).returncode


def main() -> int:
    configure_environment()
    cfg = load_config(CONFIG_PATH)
    tasks = {task["name"]: task for task in cfg["tasks"]}
    name = sys.argv[1] if len(sys.argv) > 1 else "task_vlm"
    if name not in tasks:
        raise SystemExit(f"unknown task {name!r}; choices: {list(tasks)}")
    apply_eval_env_overrides(cfg, name)
    if name == "task_ae":
        apply_ae_env_overrides(cfg)
    return run_task(cfg, tasks[name])


if __name__ == "__main__":
    raise SystemExit(main())
