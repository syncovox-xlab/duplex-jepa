"""Configuration dataclasses for Duplex-JEPA (v0.1.0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DuplexJEPAConfig:
    # Preset & scale
    model_preset: str = "300m_base"
    n_mels: int = 128
    sample_rate: int = 16000
    chunk_frames_80ms: int = 2  # 2 x 80ms = 160ms causal chunk
    left_window_80ms: int = 75  # 75 x 80ms = 6.0s causal context

    # Scale 1: 10ms Fast Conv Branch
    use_fast_branch: bool = True
    fast_dim: int = 256

    # Scale 2: 80ms/160ms Causal Audio-Tower Backbone (100% weight-aligned with 300M pretrained tower)
    downsample_hidden_size: int = 480  # 3x stride-2 Conv2d channels -> 480 * (128/8) = 7680
    max_source_positions: int = 1500
    d_model: int = 1024
    num_layers: int = 24
    num_heads: int = 16
    ffn_dim: int = 4096
    target_out_dim: int = 2048  # Post-projector output dim (ln_post -> proj1 -> GELU -> proj2)
    dropout: float = 0.0

    # Tri-branch disentangled latent dimensions
    events_dim: int = 768  # Aligns with frozen SED teacher
    other_dim: int = 512
    spk_embed_dim: int = 192
    spk_layers: tuple[int, ...] = (0, 4, 8)
    echo_layers: tuple[int, ...] = (2, 4)
    echo_window_80ms: int = 4  # 4 x 80ms = 320ms causal echo delay tolerance
    echo_conv_channels: int = 64
    action_dim: int = 256
    sem_vocab_size: int = 1024

    # Scale 3: 1.28s Slow Branch
    use_slow_branch: bool = True
    slow_stride_80ms: int = 16  # 16 x 80ms = 1.28s
    slow_dim: int = 512
    slow_layers: int = 2
    slow_heads: int = 8
    slow_window_steps: int = 48  # 48 x 1.28s = 61.44s

    # Action-conditioned future predictor g_phi
    pred_dim: int = 512
    pred_layers: int = 4
    pred_heads: int = 8
    pred_horizons_80ms: tuple[int, ...] = (4, 8, 16)  # 320ms, 640ms, 1280ms
    num_hypotheses: int = 4  # K=4 Winner-Takes-All hypotheses
    vap_num_classes: int = 256  # 2^8 joint user/AI 4-window activity states

    # Ablation switches
    teacher_mode: str = "frozen_ema"  # frozen_ema | pure_ema | sigreg
    action_mode: str = "full"  # none | pb_only | awav_film | awav_xattn | full
    future_mode: str = "wta_vap"  # l1 | wta | vap | wta_vap
    indep_mode: str = "hsic"  # none | ortho | hsic

    # Loss weights
    lambda_future: float = 0.5
    lambda_vap: float = 0.3
    lambda_reg: float = 0.1
    lambda_indep: float = 0.05
    lambda_aux_scales: float = 0.1  # Fast/slow/speaker multi-scale auxiliary losses

    # EMA schedule
    ema_momentum_start: float = 0.996
    ema_momentum_end: float = 0.9995

    # Training defaults
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 0.05
    max_steps: int = 50000
    warmup_steps: int = 2000
    grad_clip: float = 1.0
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DuplexJEPAConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs: dict[str, Any] = {}
        extra: dict[str, Any] = {}
        for k, v in raw.items():
            if k in valid_fields:
                if k in ("spk_layers", "echo_layers", "pred_horizons_80ms") and isinstance(v, list):
                    v = tuple(v)
                kwargs[k] = v
            else:
                extra[k] = v
        cfg = cls(**kwargs)
        cfg.extra = extra
        return cfg

    @classmethod
    def tiny_smoke(cls) -> "DuplexJEPAConfig":
        """Fast tiny preset for CPU/GPU unit & smoke testing."""
        return cls(
            model_preset="tiny_smoke",
            downsample_hidden_size=32,
            d_model=128,
            num_layers=4,
            num_heads=4,
            ffn_dim=256,
            target_out_dim=192,
            fast_dim=64,
            events_dim=96,
            other_dim=64,
            echo_conv_channels=16,
            action_dim=64,
            slow_dim=64,
            slow_layers=1,
            slow_heads=4,
            pred_dim=64,
            pred_layers=2,
            pred_heads=4,
            spk_layers=(0, 2),
            echo_layers=(1, 3),
        )
