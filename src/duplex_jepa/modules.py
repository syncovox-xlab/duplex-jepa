"""Core strictly-causal architectural building blocks for Duplex-JEPA."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class CausalConv1d(nn.Module):
    """Strict left-only padded 1D convolution (zero future leakage)."""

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        if self.pad_left > 0:
            x = F.pad(x, (self.pad_left, 0))
        return self.conv(x)


class CausalFastBranch(nn.Module):
    """Scale 1 (10ms): 3-layer causal depthwise-separable dilated conv capturing 10-70ms transients."""

    def __init__(self, n_mels: int, fast_dim: int) -> None:
        super().__init__()
        self.in_proj = CausalConv1d(n_mels, fast_dim, kernel_size=3, dilation=1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    CausalConv1d(fast_dim, fast_dim, kernel_size=3, dilation=d, groups=fast_dim),
                    nn.Conv1d(fast_dim, fast_dim, kernel_size=1),
                    nn.SiLU(),
                )
                for d in (1, 2, 4)
            ]
        )
        self.norm = RMSNorm(fast_dim)
        # 8x causal downsampler to inject transient residual into 80ms backbone
        self.to_80ms = CausalConv1d(fast_dim, fast_dim, kernel_size=8, stride=8)

    def forward(self, mel_10ms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # mel_10ms: [B, T_10, F]
        h = self.in_proj(mel_10ms.transpose(1, 2))
        for blk in self.blocks:
            h = h + blk(h)
        h_fast = self.norm(h.transpose(1, 2))  # [B, T_10, D_f]
        h_down = self.to_80ms(h).transpose(1, 2)  # [B, T_80, D_f]
        return h_fast, h_down


class CausalDownsampleStem(nn.Module):
    """Strict causal 8x downsampling stem: 10ms Mel [B, T_10, F] -> 80ms [B, T_80, D]."""

    def __init__(self, n_mels: int, d_model: int) -> None:
        super().__init__()
        mid = d_model // 2
        self.conv1 = CausalConv1d(n_mels, mid, kernel_size=3, stride=2)
        self.conv2 = CausalConv1d(mid, mid, kernel_size=3, stride=2)
        self.conv3 = CausalConv1d(mid, d_model, kernel_size=3, stride=2)
        self.act = nn.SiLU()
        self.norm = RMSNorm(d_model)

    def forward(self, mel_10ms: torch.Tensor) -> torch.Tensor:
        x = mel_10ms.transpose(1, 2)
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = self.conv3(x)
        return self.norm(x.transpose(1, 2))


def build_chunk_causal_mask(
    seq_len: int,
    chunk_size: int = 2,
    left_window: int = 75,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Boolean mask [T, T] where True means ALLOWED attention.

    Frames inside the same chunk (e.g. 2 x 80ms = 160ms) attend mutually;
    across chunks attention is strictly causal within `left_window` past frames.
    """
    idx = torch.arange(seq_len, device=device)
    chunk_id = idx // chunk_size
    # q can attend to k iff k's chunk <= q's chunk AND (q - k) <= left_window
    causal_chunk = chunk_id.unsqueeze(0) <= chunk_id.unsqueeze(1)
    within_window = (idx.unsqueeze(1) - idx.unsqueeze(0)) <= left_window
    return causal_chunk & within_window


class ChunkCausalSelfAttention(nn.Module):
    """Chunk-causal multi-head self-attention with sliding left window."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        chunk_size: int = 2,
        left_window: int = 75,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.chunk_size = chunk_size
        self.left_window = left_window
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, d = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
            if k.size(2) > self.left_window + self.chunk_size:
                k = k[:, :, -(self.left_window + self.chunk_size) :, :]
                v = v[:, :, -(self.left_window + self.chunk_size) :, :]
            # During streaming chunk step, all cached keys are past or current chunk
            attn_mask = None
        else:
            attn_mask = build_chunk_causal_mask(
                t, chunk_size=self.chunk_size, left_window=self.left_window, device=x.device
            )

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        return self.out_proj(out), (k.detach(), v.detach())


class ZeroInitAdaLN(nn.Module):
    """Zero-initialized FiLM/AdaLN conditioning (identity at step 0)."""

    def __init__(self, cond_dim: int, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(cond_dim, 2 * d_model)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # cond: [B, C] or [B, T, C]
        if cond.dim() == 2:
            cond = cond.unsqueeze(1)
        gamma, beta = self.proj(cond).chunk(2, dim=-1)
        return x + (gamma * self.norm(x) + beta)


class ShortWindowCausalCrossAttention(nn.Module):
    """Short-window (e.g. 4 frames = 320ms) causal Cross-Attention for echo cancellation (a_wav).

    Each frame t attends only to reference frames [t - window + 1, ..., t], tolerating
    unknown hardware playback-capture delay jitter and room reverb tail.
    """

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
        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(action_dim)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(action_dim, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        # Zero-init residual gate preserves pretrained initialization at step 0
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, a_wav: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        t_ref = a_wav.size(1)
        q = self.q_proj(self.norm_q(x)).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        kv = (
            self.kv_proj(self.norm_kv(a_wav))
            .view(b, t_ref, 2, self.num_heads, self.head_dim)
        )
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Build causal local band mask: k_idx <= q_idx and (q_idx - k_idx) < window_frames
        q_idx = torch.arange(t, device=x.device).unsqueeze(1)
        k_idx = torch.arange(t_ref, device=x.device).unsqueeze(0)
        offset = t_ref - t
        q_aligned = q_idx + offset
        mask = (k_idx <= q_aligned) & ((q_aligned - k_idx) < self.window_frames)
        # Guard against all-False rows if sequence is shorter than expected
        mask = mask | (k_idx == 0)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        return x + torch.tanh(self.gate) * self.out_proj(out)


class CausalTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        chunk_size: int = 2,
        left_window: int = 75,
        dropout: float = 0.05,
        has_spk_cond: bool = False,
        spk_dim: int = 192,
        has_echo_xattn: bool = False,
        action_dim: int = 256,
        echo_window: int = 4,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = ChunkCausalSelfAttention(
            d_model, num_heads, chunk_size=chunk_size, left_window=left_window, dropout=dropout
        )
        self.norm2 = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model, bias=False),
        )
        self.spk_cond = ZeroInitAdaLN(spk_dim, d_model) if has_spk_cond else None
        self.echo_xattn = (
            ShortWindowCausalCrossAttention(
                d_model, action_dim, num_heads=min(num_heads, 8), window_frames=echo_window
            )
            if has_echo_xattn
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        e_spk: torch.Tensor | None = None,
        a_wav: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if self.spk_cond is not None and e_spk is not None:
            x = self.spk_cond(x, e_spk)
        attn_out, new_cache = self.attn(self.norm1(x), kv_cache=kv_cache)
        x = x + attn_out
        if self.echo_xattn is not None and a_wav is not None:
            x = self.echo_xattn(x, a_wav)
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class AnchorPreservingTriBranchHead(nn.Module):
    """Tri-branch latent disentanglement head preserving pretrained dimension & distribution.

    - z_target: full d_model with zero-initialized residual (step 0 == pretrained)
    - z_events: mid-high layer fusion (H_{L-4} + H_top) -> events_dim (768D for BEATs/EAT)
    - z_other: independent projection -> other_dim (and optional align proj -> d_model)
    """

    def __init__(self, d_model: int, events_dim: int = 768, other_dim: int = 512) -> None:
        super().__init__()
        self.target_norm = RMSNorm(d_model)
        self.target_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.target_alpha = nn.Parameter(torch.zeros(1))

        self.events_proj = nn.Sequential(
            RMSNorm(2 * d_model),
            nn.Linear(2 * d_model, events_dim),
            nn.SiLU(),
            nn.Linear(events_dim, events_dim),
        )
        self.other_proj = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, other_dim),
            nn.SiLU(),
            nn.Linear(other_dim, other_dim),
        )
        self.other_to_teacher = nn.Linear(other_dim, d_model, bias=False)

    def forward(
        self, h_top: torch.Tensor, h_mid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_target = h_top + torch.tanh(self.target_alpha) * self.target_mlp(self.target_norm(h_top))
        z_events = self.events_proj(torch.cat([h_mid, h_top], dim=-1))
        z_other = self.other_proj(h_top)
        z_other_aligned = self.other_to_teacher(z_other)
        return z_target, z_events, z_other, z_other_aligned


class SlowScaleBranch(nn.Module):
    """Scale 3 (1.28s): Causal attentive pooling over 16x 80ms frames + causal Transformer."""

    def __init__(
        self,
        in_dim: int,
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
                CausalTransformerBlock(
                    d_model=slow_dim,
                    num_heads=num_heads,
                    ffn_dim=slow_dim * 4,
                    chunk_size=1,
                    left_window=window_steps,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = RMSNorm(slow_dim)

    def forward(self, z_concat: torch.Tensor) -> torch.Tensor:
        # z_concat: [B, T_80, D_in]
        b, t, _ = z_concat.shape
        n_steps = t // self.stride
        if n_steps == 0:
            # Fallback for very short clips (<1.28s)
            h = self.in_proj(z_concat)
            w = torch.softmax(self.pool_score(h), dim=1)
            pooled = (h * w).sum(dim=1, keepdim=True)
        else:
            trimmed = z_concat[:, : n_steps * self.stride, :]
            h = self.in_proj(trimmed).view(b, n_steps, self.stride, -1)
            w = torch.softmax(self.pool_score(h), dim=2)
            pooled = (h * w).sum(dim=2)  # [B, T_slow, D_s]

        x = pooled
        for layer in self.layers:
            x, _ = layer(x)
        return self.norm(x)


class ActionConditionedPredictor(nn.Module):
    """Lightweight causal predictor g_phi (~18M in 300M pilot).

    Outputs:
    1) Multi-hypothesis (K=4 WTA) future latent predictions for horizons Delta in {320, 640, 1280ms}
    2) 256-class VAP (Voice Activity Projection) logits for turn-taking & barge-in anticipation
    """

    def __init__(
        self,
        in_dim: int,
        target_out_dim: int,
        pred_dim: int = 512,
        action_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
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
                CausalTransformerBlock(
                    d_model=pred_dim,
                    num_heads=num_heads,
                    ffn_dim=pred_dim * 4,
                    chunk_size=2,
                    left_window=75,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = RMSNorm(pred_dim)

        # K=4 Winner-Takes-All future latent heads + mixture logits
        self.wta_heads = nn.Linear(pred_dim, num_hypotheses * target_out_dim)
        self.wta_pi = nn.Linear(pred_dim, num_hypotheses)

        # 256-class VAP head (4 future windows x 2 speakers = 8 bits -> 256 joint states)
        self.vap_head = nn.Linear(pred_dim, vap_num_classes)

    def forward(
        self,
        z_ctx: torch.Tensor,
        a_sem: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | dict[int, torch.Tensor]]:
        # z_ctx: [B, T, D_in]
        b, t, _ = z_ctx.shape
        h = self.in_proj(z_ctx)
        if a_sem is not None:
            h = h + self.action_proj(a_sem)

        for layer in self.layers:
            h, _ = layer(h)
        h = self.norm(h)

        vap_logits = self.vap_head(h)  # [B, T, 256]

        preds_by_horizon: dict[int, torch.Tensor] = {}
        pi_by_horizon: dict[int, torch.Tensor] = {}
        for idx, delta in enumerate(self.horizons):
            h_delta = h + self.horizon_embed.weight[idx].view(1, 1, -1)
            raw = self.wta_heads(h_delta).view(b, t, self.num_hypotheses, self.target_out_dim)
            preds_by_horizon[delta] = raw  # [B, T, K, D_out]
            pi_by_horizon[delta] = self.wta_pi(h_delta)  # [B, T, K]

        return {
            "vap_logits": vap_logits,
            "future_preds": preds_by_horizon,
            "future_pi": pi_by_horizon,
        }
