"""Duplex-JEPA full model: strictly causal 3-scale backbone + tri-branch disentanglement + g_phi."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn

from .config import DuplexJEPAConfig
from .modules import (
    ActionConditionedPredictor,
    AnchorPreservingTriBranchHead,
    CausalDownsampleStem,
    CausalFastBranch,
    CausalTransformerBlock,
    RMSNorm,
    SlowScaleBranch,
)


class DuplexJEPA(nn.Module):
    def __init__(self, cfg: DuplexJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Scale 1: 10ms Fast Branch
        self.fast_branch = (
            CausalFastBranch(cfg.n_mels, cfg.fast_dim) if cfg.use_fast_branch else None
        )
        self.fast_to_main = (
            nn.Linear(cfg.fast_dim, cfg.d_model, bias=False) if cfg.use_fast_branch else None
        )
        if self.fast_to_main is not None:
            nn.init.zeros_(self.fast_to_main.weight)

        # Scale 2: 80ms/160ms Main Stem & Echo Ref Stem
        self.stem = CausalDownsampleStem(cfg.n_mels, cfg.d_model)
        self.echo_stem = CausalDownsampleStem(cfg.n_mels, cfg.action_dim)

        # Learnable null speaker embedding for 50% dropout cold-start
        self.null_spk = nn.Parameter(torch.zeros(cfg.spk_embed_dim))

        # Action semantic encoder (pb_flag + cursor_ratio + remaining_sec + text_emb)
        self.sem_proj = nn.Sequential(
            nn.Linear(4, cfg.action_dim),
            nn.SiLU(),
            nn.Linear(cfg.action_dim, cfg.action_dim),
        )

        # Causal Backbone f_theta
        use_echo_xattn = cfg.action_mode in ("awav_xattn", "full")
        self.layers = nn.ModuleList(
            [
                CausalTransformerBlock(
                    d_model=cfg.d_model,
                    num_heads=cfg.num_heads,
                    ffn_dim=cfg.ffn_dim,
                    chunk_size=cfg.chunk_frames_80ms,
                    left_window=cfg.left_window_80ms,
                    dropout=cfg.dropout,
                    has_spk_cond=(i in cfg.spk_layers),
                    spk_dim=cfg.spk_embed_dim,
                    has_echo_xattn=(use_echo_xattn and i in cfg.echo_layers),
                    action_dim=cfg.action_dim,
                    echo_window=cfg.echo_window_80ms,
                )
                for i in range(cfg.num_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_model)

        # Anchor-Preserving Tri-Branch Disentanglement Head
        self.tri_head = AnchorPreservingTriBranchHead(
            d_model=cfg.d_model, events_dim=cfg.events_dim, other_dim=cfg.other_dim
        )

        # Lightweight shallow speaker embedding readout (from Layers 4..8)
        self.spk_readout = nn.Linear(cfg.d_model, cfg.spk_embed_dim)

        # Scale 3: 1.28s Slow Branch
        self.slow_branch = (
            SlowScaleBranch(
                in_dim=cfg.d_model + cfg.events_dim,
                slow_dim=cfg.slow_dim,
                num_layers=cfg.slow_layers,
                num_heads=cfg.slow_heads,
                stride=cfg.slow_stride_80ms,
                window_steps=cfg.slow_window_steps,
            )
            if cfg.use_slow_branch
            else None
        )

        # Action-Conditioned Predictor g_phi
        self.predictor = ActionConditionedPredictor(
            in_dim=cfg.d_model + cfg.events_dim + cfg.other_dim,
            target_out_dim=cfg.d_model + cfg.events_dim,
            pred_dim=cfg.pred_dim,
            action_dim=cfg.action_dim,
            num_layers=cfg.pred_layers,
            num_heads=cfg.pred_heads,
            horizons=cfg.pred_horizons_80ms,
            num_hypotheses=cfg.num_hypotheses,
            vap_num_classes=cfg.vap_num_classes,
        )

    def encode(
        self,
        mel_mic: torch.Tensor,
        mel_tts_ref: torch.Tensor | None = None,
        e_spk: torch.Tensor | None = None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
    ) -> dict[str, Any]:
        """Run strictly causal encoder f_theta on 10ms Log-Mel input [B, T_10, F]."""
        b = mel_mic.size(0)
        x = self.stem(mel_mic)  # [B, T_80, D]

        h_fast = None
        if self.fast_branch is not None and self.fast_to_main is not None:
            h_fast, h_down = self.fast_branch(mel_mic)
            t_min = min(x.size(1), h_down.size(1))
            x = x[:, :t_min, :] + self.fast_to_main(h_down[:, :t_min, :])

        a_wav = None
        if mel_tts_ref is not None and self.cfg.action_mode in ("awav_xattn", "full"):
            a_wav = self.echo_stem(mel_tts_ref)[:, : x.size(1), :]

        if e_spk is None:
            e_spk = self.null_spk.unsqueeze(0).expand(b, -1)

        mid_idx = max(0, self.cfg.num_layers - 5)
        spk_lo = min(4, self.cfg.num_layers - 1)
        spk_hi = min(8, self.cfg.num_layers - 1)
        spk_accum: list[torch.Tensor] = []
        h_mid = x

        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, layer in enumerate(self.layers):
            cache_i = kv_caches[i] if kv_caches is not None else None
            x, new_cache = layer(x, e_spk=e_spk, a_wav=a_wav, kv_cache=cache_i)
            new_caches.append(new_cache)
            if i == mid_idx:
                h_mid = x
            if spk_lo <= i <= spk_hi:
                spk_accum.append(x)

        h_top = self.final_norm(x)
        z_target, z_events, z_other, z_other_aligned = self.tri_head(h_top, h_mid)

        spk_feat = torch.stack(spk_accum, dim=0).mean(dim=0) if spk_accum else h_top
        spk_emb = self.spk_readout(spk_feat.mean(dim=1))  # [B, 192]

        z_slow = None
        if self.slow_branch is not None:
            z_slow = self.slow_branch(torch.cat([z_target, z_events], dim=-1))

        return {
            "h_fast": h_fast,
            "z_target": z_target,
            "z_events": z_events,
            "z_other": z_other,
            "z_other_aligned": z_other_aligned,
            "z_slow": z_slow,
            "spk_emb": spk_emb,
            "kv_caches": new_caches,
        }

    def forward(
        self,
        mel_mic: torch.Tensor,
        mel_tts_ref: torch.Tensor | None = None,
        a_sem_vec: torch.Tensor | None = None,
        e_spk: torch.Tensor | None = None,
        run_predictor: bool = True,
    ) -> dict[str, Any]:
        out = self.encode(mel_mic, mel_tts_ref=mel_tts_ref, e_spk=e_spk)
        if run_predictor:
            z_ctx = torch.cat([out["z_target"], out["z_events"], out["z_other"]], dim=-1)
            a_sem = None
            if a_sem_vec is not None and self.cfg.action_mode in ("pb_only", "full"):
                a_sem = self.sem_proj(a_sem_vec[:, : z_ctx.size(1), :])
            pred = self.predictor(z_ctx, a_sem=a_sem)
            out.update(pred)
        return out

    @torch.no_grad()
    def stream_step(
        self,
        mel_chunk_10ms: torch.Tensor,
        mel_tts_chunk_10ms: torch.Tensor | None = None,
        a_sem_chunk: torch.Tensor | None = None,
        e_spk: torch.Tensor | None = None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
    ) -> dict[str, Any]:
        """Process a single 160ms chunk (16 x 10ms frames) causally with KV-Cache."""
        out = self.encode(
            mel_chunk_10ms, mel_tts_ref=mel_tts_chunk_10ms, e_spk=e_spk, kv_caches=kv_caches
        )
        z_ctx = torch.cat([out["z_target"], out["z_events"], out["z_other"]], dim=-1)
        a_sem = self.sem_proj(a_sem_chunk) if a_sem_chunk is not None else None
        pred = self.predictor(z_ctx, a_sem=a_sem)
        out.update(pred)
        return out

    def load_pretrained_weights(self, ckpt_path: str, strict: bool = False) -> tuple[list[str], list[str]]:
        """Safely warm-start matching layers from a pretrained causal encoder checkpoint."""
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model_state = self.state_dict()
        filtered = {
            k: v for k, v in state.items() if k in model_state and model_state[k].shape == v.shape
        }
        missing, unexpected = self.load_state_dict(filtered, strict=strict)
        return missing, unexpected


class EMATargetEncoder(nn.Module):
    """Exponential Moving Average copy of DuplexJEPA encoder for future latent targets."""

    def __init__(self, student: DuplexJEPA) -> None:
        super().__init__()
        self.ema_model = copy.deepcopy(student)
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        self.ema_model.eval()

    @torch.no_grad()
    def update(self, student: DuplexJEPA, momentum: float) -> None:
        for p_ema, p_stu in zip(self.ema_model.parameters(), student.parameters()):
            p_ema.data.mul_(momentum).add_(p_stu.data, alpha=1.0 - momentum)

    @torch.no_grad()
    def forward(self, mel_mic: torch.Tensor, mel_tts_ref: torch.Tensor | None = None) -> torch.Tensor:
        out = self.ema_model.encode(mel_mic, mel_tts_ref=mel_tts_ref)
        # LayerNorm target per design specificationanti-collapse default
        zt = torch.nn.functional.layer_norm(out["z_target"], (out["z_target"].size(-1),))
        ze = torch.nn.functional.layer_norm(out["z_events"], (out["z_events"].size(-1),))
        return torch.cat([zt, ze], dim=-1)
