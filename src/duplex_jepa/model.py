"""Duplex-JEPA full model: 100% pretrained-tower weight compatible & stream-equivalent."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .config import DuplexJEPAConfig
from .modules import (
    ActionConditionedPredictor,
    AnchorPreservingTriBranchHead,
    AudioTowerBackbone,
    CausalConv2dEchoStem,
    CausalFastBranch,
    DuplexStreamState,
    ShortWindowCausalCrossAttention,
    SlowScaleBranch,
    ZeroInitAdaLN,
)


class DuplexJEPA(nn.Module):
    def __init__(self, cfg: DuplexJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Scale 1: 10ms Fast Branch + transient energy head
        self.fast_branch = (
            CausalFastBranch(cfg.n_mels, cfg.fast_dim) if cfg.use_fast_branch else None
        )
        self.fast_to_main = (
            nn.Linear(cfg.fast_dim, cfg.d_model, bias=False) if cfg.use_fast_branch else None
        )
        if self.fast_to_main is not None:
            nn.init.zeros_(self.fast_to_main.weight)
        self.fast_energy_head = (
            nn.Linear(cfg.fast_dim, 1) if cfg.use_fast_branch else None
        )

        # Scale 2: 100% weight-aligned 300M Causal Audio-Tower Backbone (exact 397 tensors)
        self.audio_tower = AudioTowerBackbone(
            n_mels=cfg.n_mels,
            downsample_hidden_size=cfg.downsample_hidden_size,
            d_model=cfg.d_model,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            ffn_dim=cfg.ffn_dim,
            target_out_dim=cfg.target_out_dim,
            max_source_positions=cfg.max_source_positions,
            chunk_size=cfg.chunk_frames_80ms,
            left_window=cfg.left_window_80ms,
            dropout=cfg.dropout,
        )

        # Conditioning side-modules (kept outside audio_tower for strict 397-key compatibility)
        self.null_spk = nn.Parameter(torch.zeros(cfg.spk_embed_dim))
        self.spk_conds = nn.ModuleDict(
            {str(i): ZeroInitAdaLN(cfg.spk_embed_dim, cfg.d_model) for i in cfg.spk_layers if i < cfg.num_layers}
        )

        use_echo_xattn = cfg.action_mode in ("awav_xattn", "full")
        self.echo_stem = (
            CausalConv2dEchoStem(cfg.n_mels, cfg.echo_conv_channels, cfg.action_dim)
            if use_echo_xattn
            else None
        )
        self.echo_xattns = (
            nn.ModuleDict(
                {
                    str(i): ShortWindowCausalCrossAttention(
                        cfg.d_model,
                        cfg.action_dim,
                        num_heads=min(cfg.num_heads, 8),
                        window_frames=cfg.echo_window_80ms,
                    )
                    for i in cfg.echo_layers
                    if i < cfg.num_layers
                }
            )
            if use_echo_xattn
            else None
        )

        use_sem = cfg.action_mode in ("pb_only", "full")
        self.sem_proj = (
            nn.Sequential(
                nn.Linear(4, cfg.action_dim),
                nn.SiLU(),
                nn.Linear(cfg.action_dim, cfg.action_dim),
            )
            if use_sem
            else None
        )

        # Anchor-Preserving Tri-Branch Disentanglement Head
        self.tri_head = AnchorPreservingTriBranchHead(
            d_model=cfg.d_model,
            target_out_dim=cfg.target_out_dim,
            events_dim=cfg.events_dim,
            other_dim=cfg.other_dim,
        )

        # Strictly causal speaker embedding readout (from Layers 4..8)
        self.spk_readout = nn.Linear(cfg.d_model, cfg.spk_embed_dim)

        # Scale 3: 1.28s Slow Branch
        self.slow_branch = (
            SlowScaleBranch(
                in_dim=cfg.target_out_dim + cfg.events_dim,
                target_out_dim=cfg.target_out_dim,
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
            in_dim=cfg.target_out_dim + cfg.events_dim + cfg.other_dim,
            target_out_dim=cfg.target_out_dim + cfg.events_dim,
            pred_dim=cfg.pred_dim,
            action_dim=cfg.action_dim,
            num_layers=cfg.pred_layers,
            num_heads=cfg.pred_heads,
            chunk_size=cfg.chunk_frames_80ms,
            left_window=cfg.left_window_80ms,
            horizons=cfg.pred_horizons_80ms,
            num_hypotheses=cfg.num_hypotheses,
            vap_num_classes=cfg.vap_num_classes,
        )

    def encode(
        self,
        mel_mic: torch.Tensor,
        mel_tts_ref: torch.Tensor | None = None,
        e_spk: torch.Tensor | None = None,
        spk_drop_mask: torch.Tensor | None = None,
        state: DuplexStreamState | None = None,
    ) -> dict[str, Any]:
        """Run strictly causal encoder f_theta on 10ms Log10-Mel input [B, T_10, F]."""
        b = mel_mic.size(0)
        offset = state.frame_offset_80ms if state is not None else 0

        x, next_mic_conv = self.audio_tower.forward_stem(
            mel_mic,
            frame_offset=offset,
            conv_caches=state.mic_conv_cache if state is not None else None,
        )  # [B, T_80, D]

        h_fast = None
        fast_energy_pred = None
        next_fast_conv = None
        if self.fast_branch is not None and self.fast_to_main is not None:
            h_fast, h_down, next_fast_conv = self.fast_branch(
                mel_mic, caches=state.fast_conv_cache if state is not None else None
            )
            t_min = min(x.size(1), h_down.size(1))
            x = x[:, :t_min, :] + self.fast_to_main(h_down[:, :t_min, :])
            if self.fast_energy_head is not None:
                fast_energy_pred = self.fast_energy_head(h_fast).squeeze(-1)

        a_wav = None
        next_echo_conv = None
        if mel_tts_ref is not None and self.echo_stem is not None:
            a_wav, next_echo_conv = self.echo_stem(
                mel_tts_ref, caches=state.echo_conv_cache if state is not None else None
            )
            a_wav = a_wav[:, : x.size(1), :]

        # Always wire self.null_spk into autograd graph when dropped or absent
        null_expanded = self.null_spk.unsqueeze(0).expand(b, -1)
        if e_spk is None:
            cond_spk = null_expanded
        elif spk_drop_mask is not None:
            mask = spk_drop_mask.to(e_spk.dtype)
            cond_spk = e_spk * (1.0 - mask) + null_expanded * mask
        else:
            cond_spk = e_spk

        mid_idx = max(0, self.cfg.num_layers - 5)
        spk_lo = min(4, self.cfg.num_layers - 1)
        spk_hi = min(8, self.cfg.num_layers - 1)
        spk_accum: list[torch.Tensor] = []
        h_mid = x

        next_bb_kv: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        next_echo_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        for i, layer in enumerate(self.audio_tower.layers):
            key = str(i)
            if key in self.spk_conds:
                x = self.spk_conds[key](x, cond_spk)
            prev_kv = (
                state.backbone_kv_caches[i]
                if (state is not None and state.backbone_kv_caches is not None)
                else None
            )
            x, new_kv = layer(x, frame_offset=offset, kv_cache=prev_kv)
            next_bb_kv.append(new_kv)

            if self.echo_xattns is not None and key in self.echo_xattns and a_wav is not None:
                prev_echo = state.echo_kv_caches.get(key) if state is not None else None
                x, new_echo = self.echo_xattns[key](
                    x, a_wav, frame_offset=offset, echo_cache=prev_echo
                )
                next_echo_kv[key] = new_echo

            if i == mid_idx:
                h_mid = x
            if spk_lo <= i <= spk_hi:
                spk_accum.append(x)

        h_top = self.audio_tower.ln_post(x)
        h_lm_base = self.audio_tower.project_to_lm(h_top)
        z_target, z_events, z_other, z_other_aligned = self.tri_head(h_top, h_lm_base, h_mid)

        # Strictly causal cumulative running mean for speaker embedding [B, T_80, 192]
        spk_feat = torch.stack(spk_accum, dim=0).mean(dim=0) if spk_accum else h_top
        t_cur = spk_feat.size(1)
        prev_sum = (
            state.spk_running_sum
            if (state is not None and state.spk_running_sum is not None)
            else spk_feat.new_zeros((b, 1, spk_feat.size(-1)))
        )
        prev_cnt = state.spk_running_count if state is not None else 0
        chunk_cumsum = prev_sum + spk_feat.cumsum(dim=1)
        counts = torch.arange(
            prev_cnt + 1, prev_cnt + t_cur + 1, device=spk_feat.device, dtype=spk_feat.dtype
        ).view(1, -1, 1)
        causal_spk_mean = chunk_cumsum / counts
        spk_emb = self.spk_readout(causal_spk_mean)

        # Scale 3: Slow Branch (1.28s = 16 x 80ms frames)
        z_slow = None
        z_slow_target_pred = None
        next_slow_buf = None
        next_slow_offset = state.slow_step_offset if state is not None else 0
        next_slow_kv = state.slow_kv_caches if state is not None else None

        if self.slow_branch is not None:
            z_cat = torch.cat([z_target, z_events], dim=-1)
            if state is not None:
                buf = (
                    torch.cat([state.slow_buffer, z_cat], dim=1)
                    if state.slow_buffer is not None
                    else z_cat
                )
                n_steps = buf.size(1) // self.cfg.slow_stride_80ms
                if n_steps > 0:
                    consume = n_steps * self.cfg.slow_stride_80ms
                    z_slow, z_slow_target_pred, next_slow_kv = self.slow_branch(
                        buf[:, :consume, :],
                        step_offset=next_slow_offset,
                        kv_caches=next_slow_kv,
                    )
                    next_slow_offset += n_steps
                    next_slow_buf = buf[:, consume:, :].detach()
                else:
                    next_slow_buf = buf.detach()
            else:
                z_slow, z_slow_target_pred, _ = self.slow_branch(z_cat)

        next_state = DuplexStreamState(
            frame_offset_80ms=offset + t_cur,
            mic_conv_cache=next_mic_conv,
            echo_conv_cache=next_echo_conv,
            fast_conv_cache=next_fast_conv,
            backbone_kv_caches=next_bb_kv,
            echo_kv_caches=next_echo_kv,
            predictor_kv_caches=state.predictor_kv_caches if state is not None else None,
            spk_running_sum=chunk_cumsum[:, -1:, :].detach(),
            spk_running_count=prev_cnt + t_cur,
            slow_buffer=next_slow_buf,
            slow_step_offset=next_slow_offset,
            slow_kv_caches=next_slow_kv,
        )

        return {
            "h_fast": h_fast,
            "fast_energy_pred": fast_energy_pred,
            "z_target": z_target,
            "z_events": z_events,
            "z_other": z_other,
            "z_other_aligned": z_other_aligned,
            "z_slow": z_slow,
            "z_slow_target_pred": z_slow_target_pred,
            "spk_emb": spk_emb,
            "stream_state": next_state,
        }

    def forward(
        self,
        mel_mic: torch.Tensor,
        mel_tts_ref: torch.Tensor | None = None,
        a_sem_vec: torch.Tensor | None = None,
        e_spk: torch.Tensor | None = None,
        spk_drop_mask: torch.Tensor | None = None,
        run_predictor: bool = True,
    ) -> dict[str, Any]:
        out = self.encode(
            mel_mic,
            mel_tts_ref=mel_tts_ref,
            e_spk=e_spk,
            spk_drop_mask=spk_drop_mask,
            state=None,
        )
        if run_predictor:
            z_ctx = torch.cat([out["z_target"], out["z_events"], out["z_other"]], dim=-1)
            a_sem = None
            if a_sem_vec is not None and self.sem_proj is not None:
                a_sem = self.sem_proj(a_sem_vec[:, : z_ctx.size(1), :])
            pred = self.predictor(z_ctx, a_sem=a_sem, frame_offset=0, kv_caches=None)
            out.update(pred)
        return out

    @torch.no_grad()
    def stream_step(
        self,
        mel_chunk_10ms: torch.Tensor,
        mel_tts_chunk_10ms: torch.Tensor | None = None,
        a_sem_chunk: torch.Tensor | None = None,
        e_spk: torch.Tensor | None = None,
        state: DuplexStreamState | None = None,
    ) -> dict[str, Any]:
        """Process a single 160ms chunk (16 x 10ms frames) with bit-exact batch equivalence."""
        if state is None:
            state = DuplexStreamState()
        offset = state.frame_offset_80ms
        out = self.encode(
            mel_chunk_10ms,
            mel_tts_ref=mel_tts_chunk_10ms,
            e_spk=e_spk,
            state=state,
        )
        next_state: DuplexStreamState = out["stream_state"]
        z_ctx = torch.cat([out["z_target"], out["z_events"], out["z_other"]], dim=-1)
        a_sem = (
            self.sem_proj(a_sem_chunk[:, : z_ctx.size(1), :])
            if (a_sem_chunk is not None and self.sem_proj is not None)
            else None
        )
        pred = self.predictor(
            z_ctx,
            a_sem=a_sem,
            frame_offset=offset,
            kv_caches=state.predictor_kv_caches,
        )
        next_state.predictor_kv_caches = pred["predictor_kv_caches"]
        out.update(pred)
        out["stream_state"] = next_state
        return out

    def load_pretrained_weights(self, ckpt_path: str | Path) -> dict[str, Any]:
        """Load pretrained audio_tower weights from .pt checkpoint or .safetensors model dir."""
        p = Path(ckpt_path)
        tower_sd = self.audio_tower.state_dict()

        if p.is_dir():
            from safetensors import safe_open

            extracted: dict[str, torch.Tensor] = {}
            for sf_file in sorted(p.glob("*.safetensors")):
                with safe_open(str(sf_file), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        if k.startswith("thinker.audio_tower."):
                            short_k = k[len("thinker.audio_tower.") :]
                            if short_k in tower_sd:
                                extracted[short_k] = f.get_tensor(k)
            missing, unexpected = self.audio_tower.load_state_dict(extracted, strict=False)
            return {
                "source": "safetensors_dir",
                "matched": len(extracted),
                "total_tower_params": len(tower_sd),
                "missing": missing,
                "unexpected": unexpected,
            }

        raw = torch.load(str(p), map_location="cpu", weights_only=False)
        if isinstance(raw, dict) and "audio_tower" in raw:
            cand = raw["audio_tower"]
            filtered = {
                k: v for k, v in cand.items() if k in tower_sd and tower_sd[k].shape == v.shape
            }
            missing, unexpected = self.audio_tower.load_state_dict(filtered, strict=False)
            return {
                "source": "audio_tower_pt",
                "matched": len(filtered),
                "total_tower_params": len(tower_sd),
                "missing": missing,
                "unexpected": unexpected,
            }

        if isinstance(raw, dict) and "model" in raw:
            raw = raw["model"]
        model_sd = self.state_dict()
        filtered = {
            k: v for k, v in raw.items() if k in model_sd and model_sd[k].shape == v.shape
        }
        missing, unexpected = self.load_state_dict(filtered, strict=False)
        return {
            "source": "full_model_pt",
            "matched": len(filtered),
            "total_tower_params": len(tower_sd),
            "missing": missing,
            "unexpected": unexpected,
        }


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
    def forward(
        self,
        mel_mic: torch.Tensor,
        mel_tts_ref: torch.Tensor | None = None,
        e_spk: torch.Tensor | None = None,
        spk_drop_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.ema_model.encode(
            mel_mic,
            mel_tts_ref=mel_tts_ref,
            e_spk=e_spk,
            spk_drop_mask=spk_drop_mask,
        )
        zt = torch.nn.functional.layer_norm(out["z_target"].float(), (out["z_target"].size(-1),))
        ze = torch.nn.functional.layer_norm(out["z_events"].float(), (out["z_events"].size(-1),))
        return torch.cat([zt, ze], dim=-1)
