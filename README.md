# Duplex-JEPA

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Benchmark](https://img.shields.io/badge/Benchmark-Duplex--World--Bench-orange)](https://github.com/syncovox-xlab/Duplex-World-Bench)
[![HF Dataset](https://img.shields.io/badge/🤗%20Dataset-Duplex--World--Bench-yellow)](https://huggingface.co/datasets/syncovox-xlab/Duplex-World-Bench)
[![DOI](https://zenodo.org/badge/github/1518959642.svg)](https://doi.org/10.5281/zenodo.25827804)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0006--2719--0694-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0006-2719-0694)

**Causal Action-Conditioned Disentangled Audio-JEPA** (`v0.1.0`) — An open-source research codebase exploring strictly causal (`160 ms` chunk) auditory world models for full-duplex speech interaction, evaluated on the standalone Mandarin Chinese (`zh-CN`) physical-acoustics benchmark **[`Duplex-World-Bench`](https://github.com/syncovox-xlab/Duplex-World-Bench)** ([HuggingFace Dataset](https://huggingface.co/datasets/syncovox-xlab/Duplex-World-Bench)).

> **Version**: `v0.1.0` (Initial open-source release; active iteration)  
> **License**: [Apache-2.0](LICENSE)  
> **Open Community**: All experiments and benchmark recipes exclusively use **public, license-verified datasets**. Contributions, dataset adapters, and baseline evaluations from the open-source community are warmly welcome!

## Overview
- **Causal Multi-Scale Streaming Encoder**: Multi-scale representations across fast acoustic transients (`10 ms`), core 2D-conv + Transformer streaming backbone (`80 ms / 160 ms` chunks, `6.0 s` sliding context), and slow session context (`1.28 s`), with bit-exact batch vs. chunk-streaming equivalence (`< 1e-6`).
- **Disentangled Acoustic Latents**: Separates target speech (`z_target`), background sound events (`z_events`), and interfering speakers (`z_other`) via frozen specialist teachers and nonlinear RBF-HSIC independence, evaluated via cross-branch Leakage Probes.
- **Action-Conditioned Future & Turn Anticipation**: Supports echo-reference and playback conditioning alongside multi-hypothesis Winner-Takes-All (`K=4`) future latent prediction and 256-class Voice Activity Projection (VAP).
- **GPU-Accelerated Online Acoustic Mixing**: Batched GPU FFTConv RIR simulation (supporting real RIR pools such as OpenSLR SLR28), echo delay/nonlinearity injection, and Slaney 128-bin causal Log10-Mel extraction.
- **Decoupled Evaluation (`Duplex-World-Bench`)**: Evaluated via the standalone [`syncovox-xlab/Duplex-World-Bench`](https://github.com/syncovox-xlab/Duplex-World-Bench) package and [HuggingFace Dataset](https://huggingface.co/datasets/syncovox-xlab/Duplex-World-Bench).

## Repository Structure
```text
duplex-jepa/
├── src/duplex_jepa/                     # Model, data stream, GPU mixer, losses, training & streaming inference
├── benchmarks/                          # Duplex-JEPA-specific evaluation & HTML viewer adapters (depends on duplex-world-bench)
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
# Optional: install standalone Duplex-World-Bench for evaluation
pip install -e ".[eval]"

PYTHONPATH="src" python tests/test_hardening.py
```

### 2. Synthetic Smoke Test (No External Data Required)
```bash
PYTHONPATH="src" python -m duplex_jepa.train --config configs/duplex_jepa_300m.yaml --synthetic-smoke-test
PYTHONPATH="src" python -m duplex_jepa.infer_stream --config configs/duplex_jepa_300m.yaml --synthetic-smoke-test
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

### 4. Evaluate on `Duplex-World-Bench` (`v0.1.0`)
```bash
# Load benchmark audio directly from HuggingFace:
#   datasets.load_dataset("syncovox-xlab/Duplex-World-Bench", "track1_streaming_16k_8k_entities", split="test")
# Or build locally via the standalone Duplex-World-Bench CLI:
python -m duplex_world_bench.build_bench --output-dir ./outputs/dwb_smoke --dry-run-synthetic

# Run Duplex-JEPA model-specific 6-track evaluation
PYTHONPATH="src:." python -m benchmarks.eval_baseline \
  --bench-dir ./outputs/dwb_smoke \
  --config configs/duplex_jepa_300m.yaml
```

## Citation
- **Author / Maintainer ORCID**: [0009-0006-2719-0694](https://orcid.org/0009-0006-2719-0694)

```bibtex
@misc{duplex_jepa_2026,
  title  = {Duplex-JEPA: Causal Action-Conditioned Disentangled Audio-JEPA},
  author = {{Syncovox XLab}},
  year   = {2026},
  url    = {https://github.com/syncovox-xlab/duplex-jepa},
  note   = {ORCID: 0009-0006-2719-0694}
}
```
