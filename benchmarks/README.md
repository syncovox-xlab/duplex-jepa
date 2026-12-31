# Duplex-JEPA Evaluation Adapters (`Duplex-World-Bench`)

The canonical benchmark suite, audio dataset, model-agnostic scorer, and leaderboard now live in the standalone repository and HuggingFace Dataset:

- **Benchmark Code & Scorer**: [syncovox-xlab/Duplex-World-Bench](https://github.com/syncovox-xlab/Duplex-World-Bench)
- **HuggingFace Audio Dataset (`v0.1.0`)**: [syncovox-xlab/Duplex-World-Bench](https://huggingface.co/datasets/syncovox-xlab/Duplex-World-Bench)

This directory retains **only `Duplex-JEPA`-specific evaluation scripts** that depend on the `duplex_jepa` model package:
- `eval_baseline.py`: End-to-end 6-track evaluation for `Duplex-JEPA` checkpoints (streaming ASR decoding with frozen LM, VAP anticipation, slow-scale profiling, and cross-branch leakage probes).
- `export_html_viewer.py`: Exports an interactive HTML inspection portal with per-clip model predictions and probe readouts.

## Usage

```bash
# Install Duplex-JEPA together with the external Duplex-World-Bench package
pip install -e ".[eval]"

# Run Duplex-JEPA evaluation against a local Duplex-World-Bench directory
python -m benchmarks.eval_baseline \
  --bench-dir /path/to/duplex_world_bench \
  --config configs/duplex_jepa_300m.yaml \
  --output-json ./outputs/eval_report.json

# Export interactive HTML viewer
python -m benchmarks.export_html_viewer \
  --bench-dir /path/to/duplex_world_bench \
  --config configs/duplex_jepa_300m.yaml
```
