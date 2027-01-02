"""Strictly causal building blocks for Duplex-JEPA (100% weight-aligned & stream-equivalent)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DuplexStreamState:
    """Complete cross-chunk causal state guaranteeing batch == stream_step (<1e-5)."""

    frame_offset_80ms: int = 0
    mic_conv_cache: list[torch.Tensor] | None = None
    echo_conv_cache: list[torch.Tensor] | None = None
    fast_conv_cache: list[torch.Tensor] | None = None
    backbone_kv_caches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None
    echo_kv_caches: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    predictor_kv_caches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None
    spk_running_sum: torch.Tensor | None = None
    spk_running_count: int = 0
    slow_buffer: torch.Tensor | None = None
    slow_step_offset: int = 0
    slow_kv_caches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt().to(x.dtype)
        return x * norm * self.weight


class SinusoidsPositionEmbedding(nn.Module):
    """Exact Whisper/Qwen3-ASR sinusoidal positional embedding ([sin, cos] concatenated)."""

    def __init__(self, length: int = 1500, channels: int = 1024, max_timescale: float = 10000.0) -> None:
        super().__init__()
        if channels % 2 != 0:
            raise ValueError("SinusoidsPositionEmbedding requires even channels")
        log_timescale_increment = math.log(max_timescale) / (channels // 2 - 1)
        inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2, dtype=torch.float32))
        scaled_time = torch.arange(length, dtype=torch.float32).unsqueeze(1) * inv_timescales.unsqueeze(0)
        emb = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)
        self.register_buffer("positional_embedding", emb, persistent=False)

    def forward(self, seq_len: int, offset: int = 0) -> torch.Tensor:
        tbl = self.positional_embedding
        idx = (torch.arange(seq_len, device=tbl.device) + offset) % tbl.size(0)
        return tbl[idx]


class CausalConv1d(nn.Module):
    """Strict left-only padded 1D convolution with exact cross-chunk streaming cache."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.pad_left = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(
        self, x: torch.Tensor, cache: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # x: [B, C, T]
        if self.pad_left > 0:
            if cache is None:
                x_pad = F.pad(x, (self.pad_left, 0))
            else:
                x_pad = torch.cat([cache, x], dim=-1)
            next_cache = x_pad[..., -self.pad_left :].detach()
        else:
            x_pad = x
            next_cache = None
        return self.conv(x_pad), next_cache


class CausalFastBranch(nn.Module):
    """Scale 1 (10ms): 3-layer causal depthwise-separable dilated conv with streaming cache."""

    def __init__(self, n_mels: int, fast_dim: int) -> None:
        super().__init__()
        self.in_proj = CausalConv1d(n_mels, fast_dim, kernel_size=3, dilation=1)
        self.dw_convs = nn.ModuleList(
            [CausalConv1d(fast_dim, fast_dim, kernel_size=3, dilation=d, groups=fast_dim) for d in (1, 2, 4)]
        )
        self.pw_convs = nn.ModuleList(
            [nn.Sequential(nn.Conv1d(fast_dim, fast_dim, kernel_size=1), nn.SiLU()) for _ in range(3)]
        )
        self.norm = nn.LayerNorm(fast_dim)
        self.to_80ms = CausalConv1d(fast_dim, fast_dim, kernel_size=8, stride=8)

    def forward(
        self, mel_10ms: torch.Tensor, caches: list[torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        # mel_10ms: [B, T_10, F]
        next_caches: list[torch.Tensor] = []
        h, c0 = self.in_proj(mel_10ms.transpose(1, 2), caches[0] if caches else None)
        assert c0 is not None
        next_caches.append(c0)

        for idx, (dw, pw) in enumerate(zip(self.dw_convs, self.pw_convs)):
            res, ci = dw(h, caches[idx + 1] if caches else None)
            assert ci is not None
            next_caches.append(ci)
            h = h + pw(res)

        h_fast = self.norm(h.transpose(1, 2))  # [B, T_10, D_f]
        h_down_raw, c_last = self.to_80ms(h_fast.transpose(1, 2), caches[4] if caches else None)
        assert c_last is not None
        next_caches.append(c_last)
        return h_fast, h_down_raw.transpose(1, 2), next_caches


def causal_conv2d_step(
    conv: nn.Conv2d, x: torch.Tensor, cache: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Conv2d with symmetric freq padding and strict left-only causal time padding.

    x: [B, C, F, T]
    """
    kh, kw = conv.kernel_size
    sh, sw = conv.stride
    pad_f = (kh - 1) // 2
    pad_t = kw - 1
    if cache is None:
        x_t = F.pad(x, (pad_t, 0, 0, 0))
    else:
        x_t = torch.cat([cache, x], dim=-1)
    next_cache = x_t[..., -pad_t:].detach()
    x_pad = F.pad(x_t, (0, 0, pad_f, pad_f))
    out = F.conv2d(x_pad, conv.weight, conv.bias, stride=(sh, sw), padding=(0, 0))
    return out, next_cache


class CausalConv2dEchoStem(nn.Module):
    """Lightweight 2D causal conv stem for echo reference waveform matching audio_tower phase."""

    def __init__(self, n_mels: int = 128, channels: int = 64, out_dim: int = 256) -> None:
        super().__init__()
        self.conv2d1 = nn.Conv2d(1, channels, kernel_size=3, stride=2)
        self.conv2d2 = nn.Conv2d(channels, channels, kernel_size=3, stride=2)
        self.conv2d3 = nn.Conv2d(channels, channels, kernel_size=3, stride=2)
        self.conv_out = nn.Linear(channels * (n_mels // 8), out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)

    def forward(
        self, mel_10ms: torch.Tensor, caches: list[torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # mel_10ms: [B, T_10, F] -> [B, 1, F, T_10]
        x = mel_10ms.transpose(1, 2).unsqueeze(1)
        x, c1 = causal_conv2d_step(self.conv2d1, x, caches[0] if caches else None)
        x = F.gelu(x)
        x, c2 = causal_conv2d_step(self.conv2d2, x, caches[1] if caches else None)
        x = F.gelu(x)
        x, c3 = causal_conv2d_step(self.conv2d3, x, caches[2] if caches else None)
        x = F.gelu(x)
        b, c, f, t = x.shape
        h = self.conv_out(x.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))
        return self.norm(h), [c1, c2, c3]


def build_index_chunk_causal_mask(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    chunk_size: int = 2,
    left_window: int = 75,
) -> torch.Tensor:
    """Exact boolean SDPA mask [1, 1, T_q, T_k] using global frame indices (True = allowed)."""
    q_c = (q_idx // max(1, chunk_size)).unsqueeze(1)  # [T_q, 1]
    k_c = (k_idx // max(1, chunk_size)).unsqueeze(0)  # [1, T_k]
    causal_ok = k_c <= q_c
    window_ok = (q_idx.unsqueeze(1) - k_idx.unsqueeze(0)) < left_window
    return (causal_ok & window_ok).unsqueeze(0).unsqueeze(0)


class AudioTowerSelfAttention(nn.Module):
    """Exact Qwen3-ASR self-attention parameter layout (q_proj, k_proj, v_proj, out_proj w/ bias)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        chunk_size: int = 2,
        left_window: int = 75,
        dropout: float = 0.0,
        is_bidirectional: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.chunk_size = chunk_size
        self.left_window = left_window
        self.dropout = dropout
        self.is_bidirectional = is_bidirectional

        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=True)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        frame_offset: int = 0,
        kv_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

        cur_idx = torch.arange(frame_offset, frame_offset + t, device=x.device, dtype=torch.long)
        if kv_cache is not None:
            k_prev, v_prev, idx_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
            all_k_idx = torch.cat([idx_prev, cur_idx], dim=0)
        else:
            all_k_idx = cur_idx

        attn_mask = (
            None
            if self.is_bidirectional
            else build_index_chunk_causal_mask(
                cur_idx, all_k_idx, chunk_size=self.chunk_size, left_window=self.left_window
            )
        )
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(b, t, d)

        # Prune keys outside future sliding window
        next_earliest_q = frame_offset + t
        keep = (next_earliest_q - all_k_idx) < self.left_window
        next_cache = (k[:, :, keep, :].detach(), v[:, :, keep, :].detach(), all_k_idx[keep].detach())
        return self.out_proj(out), next_cache


class AudioTowerLayer(nn.Module):
    """Exact Qwen3-ASR encoder layer parameter layout (16 tensors/layer)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        chunk_size: int = 2,
        left_window: int = 75,
        dropout: float = 0.0,
        is_bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(d_model)
        self.self_attn = AudioTowerSelfAttention(
            d_model, num_heads, chunk_size=chunk_size, left_window=left_window, dropout=dropout, is_bidirectional=is_bidirectional
        )
        self.final_layer_norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim, bias=True)
        self.fc2 = nn.Linear(ffn_dim, d_model, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        frame_offset: int = 0,
        kv_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        residual = x
        attn_out, next_cache = self.self_attn(
            self.self_attn_layer_norm(x), frame_offset=frame_offset, kv_cache=kv_cache
        )
        x = residual + attn_out
        residual = x
        h = F.gelu(self.fc1(self.final_layer_norm(x)))
        x = residual + self.fc2(h)
        return x, next_cache


class AudioTowerBackbone(nn.Module):
    """100% weight-compatible causal Qwen3-ASR audio_tower (exact 397 tensors in 300M config)."""

    def __init__(
        self,
        n_mels: int = 128,
        downsample_hidden_size: int = 480,
        d_model: int = 1024,
        num_layers: int = 24,
        num_heads: int = 16,
        ffn_dim: int = 4096,
        target_out_dim: int = 2048,
        max_source_positions: int = 1500,
        chunk_size: int = 2,
        left_window: int = 75,
        dropout: float = 0.0,
        is_bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.is_bidirectional = is_bidirectional
        self.conv2d1 = nn.Conv2d(1, downsample_hidden_size, kernel_size=3, stride=2)
        self.conv2d2 = nn.Conv2d(downsample_hidden_size, downsample_hidden_size, kernel_size=3, stride=2)
        self.conv2d3 = nn.Conv2d(downsample_hidden_size, downsample_hidden_size, kernel_size=3, stride=2)
        self.conv_out = nn.Linear(downsample_hidden_size * (n_mels // 8), d_model, bias=False)
        self.positional_embedding = SinusoidsPositionEmbedding(max_source_positions, d_model)

        self.layers = nn.ModuleList(
            [
                AudioTowerLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    chunk_size=chunk_size,
                    left_window=left_window,
                    dropout=dropout,
                    is_bidirectional=is_bidirectional,
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_post = nn.LayerNorm(d_model)
        self.proj1 = nn.Linear(d_model, d_model, bias=True)
        self.proj2 = nn.Linear(d_model, target_out_dim, bias=True)

    def forward_stem(
        self,
        mel_10ms: torch.Tensor,
        frame_offset: int = 0,
        conv_caches: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # mel_10ms: [B, T_10, F] -> [B, 1, F, T_10]
        x = mel_10ms.transpose(1, 2).unsqueeze(1)
        x, c1 = causal_conv2d_step(self.conv2d1, x, conv_caches[0] if conv_caches else None)
        x = F.gelu(x)
        x, c2 = causal_conv2d_step(self.conv2d2, x, conv_caches[1] if conv_caches else None)
        x = F.gelu(x)
        x, c3 = causal_conv2d_step(self.conv2d3, x, conv_caches[2] if conv_caches else None)
        x = F.gelu(x)
        b, c, f, t = x.shape
        h = self.conv_out(x.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))
        pos = self.positional_embedding(t, offset=frame_offset).unsqueeze(0).to(h.dtype)
        return h + pos, [c1, c2, c3]

    def project_to_lm(self, h_top_normed: torch.Tensor) -> torch.Tensor:
        return self.proj2(F.gelu(self.proj1(h_top_normed)))


class ZeroInitAdaLN(nn.Module):
    """Zero-initialized FiLM/AdaLN conditioning (identity at step 0)."""

    def __init__(self, cond_dim: int, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(cond_dim, 2 * d_model)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if cond.dim() == 2:
            cond = cond.unsqueeze(1)
        gamma, beta = self.proj(cond).chunk(2, dim=-1)
        return x + (gamma * self.norm(x) + beta)


class ShortWindowCausalCrossAttention(nn.Module):
    """Index-aware short-window (4 frames = 320ms) causal Cross-Attention for echo cancellation."""

    def __init__(
        self,
        d_model: int,
        action_dim: int,
        num_heads: int = 8,
        window_frames: int = 4,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.window_frames = window_frames
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(action_dim)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(action_dim, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        a_wav: torch.Tensor,
        frame_offset: int = 0,
        echo_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, d = x.shape
        cur_idx = torch.arange(frame_offset, frame_offset + t, device=x.device, dtype=torch.long)

        if echo_cache is not None:
            a_prev, idx_prev = echo_cache
            a_all = torch.cat([a_prev, a_wav], dim=1)
            a_idx = torch.cat([idx_prev, cur_idx], dim=0)
        else:
            a_all = a_wav
            a_idx = cur_idx

        t_ref = a_all.size(1)
        q = self.q_proj(self.norm_q(x)).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(a_all)).view(b, t_ref, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        mask = (a_idx.unsqueeze(0) <= cur_idx.unsqueeze(1)) & (
            (cur_idx.unsqueeze(1) - a_idx.unsqueeze(0)) < self.window_frames
        )
        mask = mask.unsqueeze(0).unsqueeze(0)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).contiguous().view(b, t, d)

        next_earliest = frame_offset + t
        keep = (next_earliest - a_idx) < self.window_frames
        next_cache = (a_all[:, keep, :].detach(), a_idx[keep].detach())
        return x + torch.tanh(self.gate) * self.out_proj(out), next_cache


class AnchorPreservingTriBranchHead(nn.Module):
    """Tri-branch disentanglement head preserving exact pretrained 2048D LM feature anchor."""

    def __init__(
        self,
        d_model: int = 1024,
        target_out_dim: int = 2048,
        events_dim: int = 768,
        other_dim: int = 512,
    ) -> None:
        super().__init__()
        self.target_norm = nn.LayerNorm(d_model)
        self.target_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, target_out_dim),
        )
        self.target_alpha = nn.Parameter(torch.zeros(1))

        self.events_proj = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, events_dim),
            nn.GELU(),
            nn.Linear(events_dim, events_dim),
        )
        self.other_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, other_dim),
            nn.GELU(),
            nn.Linear(other_dim, other_dim),
        )
        self.other_to_teacher = nn.Linear(other_dim, target_out_dim, bias=False)

    def forward(
        self,
        h_top_normed: torch.Tensor,
        h_lm_base: torch.Tensor,
        h_mid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_target = h_lm_base + torch.tanh(self.target_alpha) * self.target_mlp(
            self.target_norm(h_top_normed)
        )
        z_events = self.events_proj(torch.cat([h_mid, h_top_normed], dim=-1))
        z_other = self.other_proj(h_top_normed)
        z_other_aligned = self.other_to_teacher(z_other)
        return z_target, z_events, z_other, z_other_aligned


class SlowScaleBranch(nn.Module):
    """Scale 3 (1.28s): Causal attentive pooling over 16x 80ms frames + causal Transformer."""

    def __init__(
        self,
        in_dim: int,
        target_out_dim: int = 2048,
        slow_dim: int = 512,
        num_layers: int = 2,
        num_heads: int = 8,
        stride: int = 16,
        window_steps: int = 48,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.in_proj = nn.Linear(in_dim, slow_dim)
        self.pool_score = nn.Linear(slow_dim, 1)
        self.layers = nn.ModuleList(
            [
                AudioTowerLayer(
                    d_model=slow_dim,
                    num_heads=num_heads,
                    ffn_dim=slow_dim * 4,
                    chunk_size=1,
                    left_window=window_steps,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(slow_dim)
        self.slow_to_target = nn.Linear(slow_dim, target_out_dim)

    def forward(
        self,
        z_concat: torch.Tensor,
        step_offset: int = 0,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        b, t, _ = z_concat.shape
        n_steps = t // self.stride
        if n_steps == 0:
            return (
                z_concat.new_zeros((b, 0, self.norm.normalized_shape[0])),
                z_concat.new_zeros((b, 0, self.slow_to_target.out_features)),
                kv_caches or [],
            )

        trimmed = z_concat[:, : n_steps * self.stride, :]
        h = self.in_proj(trimmed).view(b, n_steps, self.stride, -1)
        w = torch.softmax(self.pool_score(h), dim=2)
        x = (h * w).sum(dim=2)  # [B, T_slow, D_s]

        next_caches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            ci = kv_caches[idx] if kv_caches else None
            x, nci = layer(x, frame_offset=step_offset, kv_cache=ci)
            next_caches.append(nci)

        z_slow = self.norm(x)
        return z_slow, self.slow_to_target(z_slow), next_caches


class ActionConditionedPredictor(nn.Module):
    """Causal predictor g_phi with full streaming KV-cache equivalence."""

    def __init__(
        self,
        in_dim: int,
        target_out_dim: int,
        pred_dim: int = 512,
        action_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        chunk_size: int = 2,
        left_window: int = 75,
        horizons: tuple[int, ...] = (4, 8, 16),
        num_hypotheses: int = 4,
        vap_num_classes: int = 256,
    ) -> None:
        super().__init__()
        self.horizons = horizons
        self.num_hypotheses = num_hypotheses
        self.target_out_dim = target_out_dim

        self.in_proj = nn.Linear(in_dim, pred_dim)
        self.action_proj = nn.Linear(action_dim, pred_dim)
        self.horizon_embed = nn.Embedding(len(horizons), pred_dim)
        self.layers = nn.ModuleList(
            [
                AudioTowerLayer(
                    d_model=pred_dim,
                    num_heads=num_heads,
                    ffn_dim=pred_dim * 4,
                    chunk_size=chunk_size,
                    left_window=left_window,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(pred_dim)
        self.wta_heads = nn.Linear(pred_dim, num_hypotheses * target_out_dim)
        self.wta_pi = nn.Linear(pred_dim, num_hypotheses)
        self.vap_head = nn.Linear(pred_dim, vap_num_classes)

    def forward(
        self,
        z_ctx: torch.Tensor,
        a_sem: torch.Tensor | None = None,
        frame_offset: int = 0,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    ) -> dict[str, object]:
        b, t, _ = z_ctx.shape
        h = self.in_proj(z_ctx)
        if a_sem is not None:
            h = h + self.action_proj(a_sem)

        next_caches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            ci = kv_caches[idx] if kv_caches else None
            h, nci = layer(h, frame_offset=frame_offset, kv_cache=ci)
            next_caches.append(nci)
        h = self.norm(h)

        vap_logits = self.vap_head(h)
        preds_by_horizon: dict[int, torch.Tensor] = {}
        pi_by_horizon: dict[int, torch.Tensor] = {}
        for idx, delta in enumerate(self.horizons):
            h_delta = h + self.horizon_embed.weight[idx].view(1, 1, -1)
            raw = self.wta_heads(h_delta).view(b, t, self.num_hypotheses, self.target_out_dim)
            preds_by_horizon[delta] = raw
            pi_by_horizon[delta] = self.wta_pi(h_delta)

        return {
            "vap_logits": vap_logits,
            "future_preds": preds_by_horizon,
            "future_pi": pi_by_horizon,
            "predictor_kv_caches": next_caches,
        }
