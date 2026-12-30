"""Joint loss functions for Duplex-JEPA:

1. Privileged frozen-teacher current-frame alignment (Smooth-L1 + Cosine)
2. Multi-hypothesis Winner-Takes-All (WTA) future latent prediction
3. 256-class Voice Activity Projection (VAP) auxiliary cross-entropy
4. Nonlinear RBF-HSIC independence regularization (+ linear ortho ablation)
5. LeJEPA-style SIGReg isotropic Gaussian anti-collapse regularization (ablation)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def teacher_align_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Smooth-L1 + Cosine alignment to frozen specialist teacher."""
    s_norm = F.layer_norm(student, (student.size(-1),))
    t_norm = F.layer_norm(teacher.detach(), (teacher.size(-1),))
    l1 = F.smooth_l1_loss(s_norm, t_norm)
    cos = 1.0 - F.cosine_similarity(s_norm, t_norm, dim=-1).mean()
    return l1 + 0.5 * cos


def wta_future_loss(
    preds_by_horizon: dict[int, torch.Tensor],
    pi_by_horizon: dict[int, torch.Tensor],
    target_seq: torch.Tensor,
    mode: str = "wta_vap",
) -> torch.Tensor:
    """Multi-hypothesis Winner-Takes-All future latent loss across Delta in {4, 8, 16} frames."""
    total = target_seq.new_zeros(())
    count = 0
    for delta, preds in preds_by_horizon.items():
        # preds: [B, T, K, D], target_seq: [B, T, D]
        if target_seq.size(1) <= delta:
            continue
        p = preds[:, :-delta, :, :]  # [B, T', K, D]
        y = target_seq[:, delta:, :].unsqueeze(2).detach()  # [B, T', 1, D]

        if mode == "l1":
            # Deterministic single-hypothesis ablation
            loss_h = F.smooth_l1_loss(p[:, :, 0, :], y.squeeze(2))
        else:
            # Per-hypothesis Smooth-L1 error: [B, T', K]
            err = F.smooth_l1_loss(p, y.expand_as(p), reduction="none").mean(dim=-1)
            min_err, best_k = err.min(dim=-1)  # [B, T']
            # Train mixture logits pi to predict winning hypothesis
            pi_logits = pi_by_horizon[delta][:, :-delta, :]
            pi_ce = F.cross_entropy(pi_logits.reshape(-1, pi_logits.size(-1)), best_k.reshape(-1))
            loss_h = min_err.mean() + 0.1 * pi_ce

        total = total + loss_h
        count += 1
    return total / max(count, 1)


def build_vap_targets_from_vad(
    user_vad_80ms: torch.Tensor,
    ai_vad_80ms: torch.Tensor,
    windows_frames: tuple[tuple[int, int], ...] = ((0, 2), (2, 7), (7, 15), (15, 25)),
) -> torch.Tensor:
    """Construct 256-class VAP targets (0..255) directly from dual-channel binary VAD [B, T].

    4 future windows (~0-160ms, 160-560ms, 560-1200ms, 1200-2000ms) x 2 speakers = 8 bits.
    """
    b, t = user_vad_80ms.shape
    device = user_vad_80ms.device
    bits = torch.zeros(b, t, 8, dtype=torch.long, device=device)

    for w_idx, (start, end) in enumerate(windows_frames):
        # Average activity in [t + start, t + end)
        for spk_offset, vad in ((0, user_vad_80ms), (4, ai_vad_80ms)):
            padded = F.pad(vad.float(), (0, end), value=0.0)
            # Sliding window sum
            win_len = max(end - start, 1)
            acc = torch.zeros(b, t, device=device)
            for s in range(start, end):
                acc = acc + padded[:, s : s + t]
            bits[:, :, spk_offset + w_idx] = (acc / win_len >= 0.5).long()

    powers = (2 ** torch.arange(8, device=device, dtype=torch.long)).view(1, 1, 8)
    return (bits * powers).sum(dim=-1)  # [B, T] in [0, 255]


def vap_loss(vap_logits: torch.Tensor, vap_targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(vap_logits.reshape(-1, vap_logits.size(-1)), vap_targets.reshape(-1))


def rbf_hsic_loss(x: torch.Tensor, y: torch.Tensor, max_samples: int = 256) -> torch.Tensor:
    """Unbiased-style RBF-kernel Hilbert-Schmidt Independence Criterion (HSIC) between two branches.

    Subsamples frames to `max_samples` for O(N^2) efficiency on GPU.
    """
    x_flat = x.reshape(-1, x.size(-1))
    y_flat = y.reshape(-1, y.size(-1))
    n = x_flat.size(0)
    if n > max_samples:
        idx = torch.randperm(n, device=x.device)[:max_samples]
        x_flat = x_flat[idx]
        y_flat = y_flat[idx]
        n = max_samples

    x_flat = F.normalize(x_flat, dim=-1)
    y_flat = F.normalize(y_flat, dim=-1)

    dist_x = torch.cdist(x_flat, x_flat, p=2).pow(2)
    dist_y = torch.cdist(y_flat, y_flat, p=2).pow(2)
    sigma_x = torch.median(dist_x).detach().clamp(min=1e-4)
    sigma_y = torch.median(dist_y).detach().clamp(min=1e-4)

    kx = torch.exp(-dist_x / (2.0 * sigma_x))
    ky = torch.exp(-dist_y / (2.0 * sigma_y))

    # Center kernel matrices: H K H
    kx_c = kx - kx.mean(dim=0, keepdim=True) - kx.mean(dim=1, keepdim=True) + kx.mean()
    ky_c = ky - ky.mean(dim=0, keepdim=True) - ky.mean(dim=1, keepdim=True) + ky.mean()
    return (kx_c * ky_c).sum() / max((n - 1) ** 2, 1)


def linear_ortho_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Linear cross-covariance orthogonality ablation baseline."""
    x_flat = x.reshape(-1, x.size(-1))
    y_flat = y.reshape(-1, y.size(-1))
    x_c = x_flat - x_flat.mean(dim=0, keepdim=True)
    y_c = y_flat - y_flat.mean(dim=0, keepdim=True)
    cov = (x_c.T @ y_c) / max(x_flat.size(0) - 1, 1)
    return cov.pow(2).mean()


def sigreg_loss(z: torch.Tensor, num_slices: int = 32) -> torch.Tensor:
    """Lightweight LeJEPA-inspired Sketched Isotropic Gaussian Regularization (SIGReg).

    Projects representations onto random unit directions and penalizes deviation from N(0, 1)
    via characteristic function matching (mean/variance/kurtosis proxy).
    """
    z_flat = z.reshape(-1, z.size(-1))
    d = z_flat.size(-1)
    dirs = torch.randn(d, num_slices, device=z.device, dtype=z.dtype)
    dirs = F.normalize(dirs, dim=0)
    proj = z_flat @ dirs  # [N, S]

    # Empirical characteristic function E[exp(i t u)] vs standard normal exp(-t^2 / 2)
    t_grid = torch.linspace(-2.0, 2.0, 9, device=z.device, dtype=z.dtype).view(1, 1, -1)
    phase = proj.unsqueeze(-1) * t_grid  # [N, S, 9]
    ecf_real = torch.cos(phase).mean(dim=0)
    ecf_imag = torch.sin(phase).mean(dim=0)
    target_real = torch.exp(-0.5 * t_grid.squeeze(0).pow(2))
    return (ecf_real - target_real).pow(2).mean() + ecf_imag.pow(2).mean()
