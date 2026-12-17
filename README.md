# SnapVLA Evaluation Setup

This anonymous GitHub repository is provided alongside our paper submission to facilitate the reproducibility of our work during the review process. We release the evaluation scripts and our RL-trained checkpoint, enabling reviewers to reproduce the corresponding results on NAVSIM v1.

This document describes how to set up the environment on a Linux GPU server and run the NAVSIM VLM evaluation.

**Evaluation entry point:** `eval_launcher/run_eval.py`

**RL-trained checkpoint:** `[<path-to-checkpoint>](https://huggingface.co/snapvla-rl-91/snapvla-rl-91)`



## 1. Requirements

| Item | Requirement |
|---|---|
| OS | Ubuntu 22.04 or newer |
| Python | 3.10 (recommended) or 3.11 |
| GPU | NVIDIA GPU (e.g., A800); multi-GPU supported |
| CUDA | 12.4 (matching PyTorch 2.6.0) |
| System memory | ≥ 40 GB |

## 2. Installation

```bash
# 1) Create the environment
conda create -n snapvla python=3.10 -y
conda activate snapvla
python -m pip install --upgrade pip setuptools wheel

# 2) Install CUDA-enabled PyTorch (installed separately first to ensure
#    the cu124 wheel is selected)
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124

# 3) Install this repository (from the repository root)
cd /path/to/snapvla
python -m pip install -e .
```

## 3. Dataset Preparation

Prepare the OpenScene/NAVSIM dataset with the following layout:

```text
${OPENSCENE_DATA_ROOT}/
├── map/                  # nuPlan maps
├── metric_cache_v1/
│   └── test/
├── navsim_logs/
│   └── test/
└── sensor_blobs/
    └── test/
```

Set the environment variable:

```bash
export OPENSCENE_DATA_ROOT=/path/to/openscene-v1.1
```

`NUPLAN_MAPS_ROOT`, `NUPLAN_MAP_VERSION`, and `NAVSIM_EXP_ROOT` are derived
automatically by the launcher (defaulting to `$OPENSCENE_DATA_ROOT/map`,
`nuplan-maps-v1.0`, and `<repo>/outputs` respectively). Export them manually
only if non-default values are needed.

## 4. Running the Evaluation

```bash
# 1) Point to the model checkpoint (a released or locally trained
#    checkpoint directory)
export EVAL_CHECKPOINT=/path/to/vlm-checkpoint

# 2) Launch the evaluation
python eval_launcher/run_eval.py task_vlm
```

Results are written to
`${NAVSIM_EXP_ROOT}/new_result/<dataset>/<model_name>/ckpt_<id>_vlm/`.

For debugging, the following environment variables are available:

| Variable | Description | Default |
|---|---|---|
| `EVAL_DRY_RUN` | Print the resolved command without executing when set to `1` | Off |
| `EVAL_MAX_SCENES` | Limit the number of evaluated scenes | All scenes |
| `EVAL_DATASET` | Evaluation split (`navtest` / `navtrain`) | `navtest` |

## 5. Troubleshooting

**Hydra cannot find a configuration**

Commands must be run from the repository root, and the repository must be
installed in editable mode:

```bash
cd /path/to/snapvla && python -m pip install -e .
```

**Maps or sensor blobs not found**

Check that the environment variables point to valid locations, and verify
the dataset layout described in Section 3:

```bash
echo "${OPENSCENE_DATA_ROOT}"; echo "${NUPLAN_MAPS_ROOT}"
```

**Ray starts without GPUs**

```bash
echo "${CUDA_VISIBLE_DEVICES}"
python -c "import torch; print(torch.cuda.device_count())"
```

The evaluation uses 8 GPUs (`0-7`) by default. If a different number of GPUs
is available, edit `defaults.cuda_visible_devices` in
`eval_launcher/config.yaml`.

## 6. License

This project is released under the Apache License 2.0. See [LICENSE](LICENSE)
for details.

The `navsim/`, `nuplan/`, and `llava/` directories contain code derived from
the NAVSIM, nuPlan, and LLaVA projects respectively, which remain subject to
their original licenses and copyright notices.
