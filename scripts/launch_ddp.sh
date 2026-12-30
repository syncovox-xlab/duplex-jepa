#!/usr/bin/env bash
# Generic multi-GPU DDP launcher for Duplex-JEPA (v0.1.0).
# Example:
#   export DUPLEX_JEPA_DATA_DIR=/path/to/public_data
#   export DUPLEX_JEPA_OUT_DIR=./runs/exp_300m
#   export INIT_ENCODER_CKPT=/path/to/pretrained_causal_enc.pt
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
