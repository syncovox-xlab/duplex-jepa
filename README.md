# Duplex-JEPA

**Causal Action-Conditioned Disentangled Audio-JEPA** (`v0.1.0`) — An open-source research codebase exploring strictly causal (`160 ms` chunk) auditory world models for full-duplex speech interaction, together with the physical-acoustics benchmark **`Duplex-World-Bench`** (`v0.1.0`).

> **Version**: `v0.1.0` (Initial open-source release; active iteration)  
> **License**: [Apache-2.0](LICENSE)  
> **Open Community**: All experiments and benchmark recipes exclusively use **public, license-verified datasets**. Contributions, dataset adapters, and baseline evaluations from the open-source community are warmly welcome!

## Overview
- **Causal Multi-Scale Streaming Encoder**: Multi-scale representations across fast acoustic transients (`10 ms`), core 2D-conv + Transformer streaming backbone (`80 ms / 160 ms` chunks, `6.0 s` sliding context), and slow session context (`1.28 s`), with bit-exact batch vs. chunk-streaming equivalence (`< 1e-6`).
- **Disentangled Acoustic Latents**: Separates target speech (`z_target`), background sound events (`z_events`), and interfering speakers (`z_other`) via frozen specialist teachers and nonlinear RBF-HSIC independence, evaluated via cross-branch Leakage Probes.
- **Action-Conditioned Future & Turn Anticipation**: Supports echo-reference and playback conditioning alongside multi-hypothesis Winner-Takes-All (`K=4`) future latent prediction and 256-class Voice Activity Projection (VAP).
- **GPU-Accelerated Online Acoustic Mixing**: Batched GPU FFTConv RIR simulation (supporting real RIR pools such as OpenSLR SLR28), echo delay/nonlinearity injection, and Slaney 128-bin causal Log10-Mel extraction.
- **`Duplex-World-Bench` (`v0.1.0`)**: Reproducible 6-track physical-acoustics evaluation suite built from public corpora.

## Repository Structure
```text
duplex-jepa/
├── src/duplex_jepa/                     # Model, data stream, GPU mixer, losses, training & streaming inference
├── benchmarks/duplex_world_bench/       # 6-track benchmark builder, acoustic simulator & evaluator
├── configs/
│   └── duplex_jepa_300m.yaml            # Default 300M model & pretraining configuration
├── scripts/
│   ├── prepare_public_manifests.py      # Build standardized JSONL manifests from public corpora
│   └── launch_ddp.sh                    # Multi-GPU torchrun launcher
└── tests/
    └── test_hardening.py                # 4-part causality, streaming equivalence, weight & DDP test suite
```

## Quick Start

### 1. Installation & Verification Suite
```bash
pip install -r requirements.txt
pip install -e .
PYTHONPATH="src:benchmarks" python tests/test_hardening.py
```

### 2. Synthetic Smoke Test (No External Data Required)
```bash
PYTHONPATH="src:benchmarks" python -m duplex_jepa.train --config configs/duplex_jepa_300m.yaml --synthetic-smoke-test
PYTHONPATH="src:benchmarks" python -m duplex_jepa.infer_stream --config configs/duplex_jepa_300m.yaml --synthetic-smoke-test
```

### 3. Prepare Public Dataset Manifests & Launch Pretraining
```bash
python scripts/prepare_public_manifests.py \
  --out-dir ./data/public_manifests \
  --speech-dir /path/to/public_speech \
  --event-dir /path/to/public_sound_events \
  --rir-dir /path/to/public_rirs

export DUPLEX_JEPA_DATA_DIR=./data/public_manifests
export INIT_ENCODER_CKPT=/path/to/pretrained_speech_encoder
export SED_TEACHER_CKPT=/path/to/pretrained_sed_encoder
export DUPLEX_JEPA_OUT_DIR=./runs/exp_300m
bash scripts/launch_ddp.sh 8 configs/duplex_jepa_300m.yaml
```

### 4. Build & Dry-Run `Duplex-World-Bench` (`v0.1.0`)
```bash
PYTHONPATH="src:benchmarks" python -m duplex_world_bench.build_bench --output-dir ./outputs/dwb_smoke --dry-run-synthetic
PYTHONPATH="src:benchmarks" python -m duplex_world_bench.evaluate --bench-dir ./outputs/dwb_smoke --run-leakage-smoke
```
