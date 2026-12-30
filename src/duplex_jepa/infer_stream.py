"""Strictly causal 160ms streaming inference prototype + Tier B LLM Context Adapter."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from .config import DuplexJEPAConfig
from .model import DuplexJEPA


@dataclass
class TierBContextCard:
    """Delta-only structured acoustic state card injected sparsely into external LLMs."""

    chunk_idx: int
    vap_barge_in_prob: float
    barge_in_alert: bool
    other_energy: float
    event_energy: float

    def to_xml_tag(self) -> str:
        return (
            f"<auditory_ctx chunk='{self.chunk_idx}' "
            f"vap_barge_in='{self.vap_barge_in_prob:.2f}' "
            f"alert='{int(self.barge_in_alert)}' "
            f"other_norm='{self.other_energy:.2f}' "
            f"event_norm='{self.event_energy:.2f}'/>"
        )


def vap_probs_to_user_bargein(vap_logits: torch.Tensor) -> torch.Tensor:
    """Aggregate 256-class VAP distribution into P(user speaks in next 0-560ms)."""
    probs = torch.softmax(vap_logits, dim=-1)  # [..., 256]
    # Bits 0 and 1 represent user activity in windows 0-160ms and 160-560ms
    cls_ids = torch.arange(256, device=vap_logits.device)
    user_soon_mask = ((cls_ids & 0b00000011) != 0).float()
    return (probs * user_soon_mask).sum(dim=-1)


@torch.no_grad()
def run_streaming_demo(
    cfg: DuplexJEPAConfig,
    ckpt_path: Path | None = None,
    num_chunks: int = 10,
    bargein_threshold: float = 0.65,
) -> list[dict[str, object]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DuplexJEPA(cfg).to(device).eval()
    if ckpt_path is not None and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"] if "model" in state else state, strict=False)

    kv_caches = None
    last_alert = False
    outputs: list[dict[str, object]] = []

    # 160ms chunk = 16 frames @ 10ms = 2 frames @ 80ms
    for c in range(num_chunks):
        mel_chunk = torch.randn(1, 16, cfg.n_mels, device=device)
        mel_tts_chunk = torch.randn(1, 16, cfg.n_mels, device=device) * 0.2
        a_sem_chunk = torch.tensor([[[1.0, c / max(num_chunks, 1), 1.0 - c / max(num_chunks, 1), 0.0]]] * 2, device=device).transpose(0, 1)

        out = model.stream_step(
            mel_chunk_10ms=mel_chunk,
            mel_tts_chunk_10ms=mel_tts_chunk,
            a_sem_chunk=a_sem_chunk,
            kv_caches=kv_caches,
        )
        kv_caches = out["kv_caches"]

        p_barge = float(vap_probs_to_user_bargein(out["vap_logits"])[0, -1].item())
        alert = p_barge >= bargein_threshold
        card = TierBContextCard(
            chunk_idx=c,
            vap_barge_in_prob=p_barge,
            barge_in_alert=alert,
            other_energy=float(out["z_other"].norm(dim=-1).mean().item()),
            event_energy=float(out["z_events"].norm(dim=-1).mean().item()),
        )

        # Delta-only emission rule for Tier B LLM Context Adapter
        emitted_tag = card.to_xml_tag() if (c == 0 or alert != last_alert) else None
        last_alert = alert

        outputs.append(
            {
                "chunk_idx": c,
                "time_ms": (c + 1) * 160,
                "z_target_shape": list(out["z_target"].shape),
                "vap_barge_in_prob": round(p_barge, 4),
                "tier_b_delta_tag": emitted_tag,
            }
        )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Duplex-JEPA 160ms Causal Streaming Inference")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--num-chunks", type=int, default=8)
    parser.add_argument("--synthetic-smoke-test", action="store_true")
    args = parser.parse_args()

    cfg = DuplexJEPAConfig.tiny_smoke() if args.synthetic_smoke_test else DuplexJEPAConfig.from_yaml(args.config)
    results = run_streaming_demo(cfg, ckpt_path=args.ckpt, num_chunks=args.num_chunks)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
