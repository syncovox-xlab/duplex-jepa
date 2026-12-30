#!/usr/bin/env bash
# Generic multi-GPU DDP launcher for Duplex-JEPA (v0.1.0).
# Supply local paths via environment variables (do not hardcode private paths).
#
# Example:
#   export DUPLEX_JEPA_DATA_DIR=./data/public_manifests
#   export INIT_ENCODER_CKPT=/path/to/pretrained_speech_model
#   export SED_TEACHER_CKPT=/path/to/pretrained_sed_model
#   export DUPLEX_JEPA_OUT_DIR=./runs/exp_300m
#   bash scripts/launch_ddp.sh 8 configs/duplex_jepa_300m.yaml

set -euo pipefail

NPROC_PER_NODE="${1:-8}"
CONFIG_PATH="${2:-configs/duplex_jepa_300m.yaml}"
OUT_DIR="${DUPLEX_JEPA_OUT_DIR:-./runs/exp_300m}"

PYTHONPATH="src:benchmarks:${PYTHONPATH:-}" \
torchrun \
  --standalone \
  --nproc_per_node="${NPROC_PER_NODE}" \
  -m duplex_jepa.train \
  --config "${CONFIG_PATH}" \
  --out-dir "${OUT_DIR}"
