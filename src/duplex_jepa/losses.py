"""Joint loss functions for Duplex-JEPA (FP32-hardened under BF16 AMP):

1. Privileged frozen-teacher current-frame alignment (Smooth-L1 + Cosine)
2. Multi-hypothesis Winner-Takes-All (WTA) future latent prediction
3. 256-class Voice Activity Projection (VAP) auxiliary cross-entropy
4. Nonlinear RBF-HSIC independence regularization (+ linear ortho ablation)
5. Sketched Isotropic Gaussian Regularization (SIGReg) anti-collapse loss
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def teacher_align_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Smooth-L1 + Cosine alignment in FP32 to frozen specialist teacher."""
    s = student.float()
    t = teacher.detach().float()
    s_norm = F.layer_norm(s, (s.size(-1),))
    t_norm = F.layer_norm(t, (t.size(-1),))
    l1 = F.smooth_l1_loss(s_norm, t_norm, beta=0.5)
    cos = 1.0 - F.cosine_similarity(s_norm, t_norm, dim=-1).mean()
    return l1 + 0.5 * cos


def wta_future_loss(
    preds_by_horizon: dict[int, torch.Tensor],
    pi_by_horizon: dict[int, torch.Tensor],
    target_seq: torch.Tensor,
    mode: str = "wta_vap",
) -> torch.Tensor:
    """Multi-hypothesis Winner-Takes-All future latent loss across Delta in {4, 8, 16} frames."""
    target_f = target_seq.detach().float()
    total = target_f.new_zeros(())
    count = 0
    for delta, preds in preds_by_horizon.items():
        if target_f.size(1) <= delta:
            continue
        p = preds[:, :-delta, :, :].float()  # [B, T', K, D]
        y = target_f[:, delta:, :].unsqueeze(2)  # [B, T', 1, D]

        if mode == "l1":
            loss_h = F.smooth_l1_loss(p[:, :, 0, :], y.squeeze(2))
        else:
            err = F.smooth_l1_loss(p, y.expand_as(p), reduction="none").mean(dim=-1)
            min_err, best_k = err.min(dim=-1)
            pi_logits = pi_by_horizon[delta][:, :-delta, :].float()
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
    """Construct 256-class VAP targets (0..255) directly from dual-channel binary VAD [B, T]."""
    b, t = user_vad_80ms.shape
    device = user_vad_80ms.device
    bits = torch.zeros(b, t, 8, dtype=torch.long, device=device)

    for w_idx, (start, end) in enumerate(windows_frames):
        for spk_offset, vad in ((0, user_vad_80ms), (4, ai_vad_80ms)):
            padded = F.pad(vad.float(), (0, end), value=0.0)
            win_len = max(end - start, 1)
            acc = torch.zeros(b, t, device=device)
            for s in range(start, end):
                acc = acc + padded[:, s : s + t]
            bits[:, :, spk_offset + w_idx] = (acc / win_len >= 0.5).long()

    powers = (2 ** torch.arange(8, device=device, dtype=torch.long)).view(1, 1, 8)
    return (bits * powers).sum(dim=-1)


def vap_loss(vap_logits: torch.Tensor, vap_targets: torch.Tensor) -> torch.Tensor:
    logits_f = vap_logits.float()
    return F.cross_entropy(logits_f.reshape(-1, logits_f.size(-1)), vap_targets.reshape(-1))


def rbf_hsic_loss(x: torch.Tensor, y: torch.Tensor, max_samples: int = 256) -> torch.Tensor:
    """FP32 RBF-kernel Hilbert-Schmidt Independence Criterion (HSIC) between two branches."""
    x_flat = x.float().reshape(-1, x.size(-1))
    y_flat = y.float().reshape(-1, y.size(-1))
    n = x_flat.size(0)
    if n < 4:
        return x_flat.new_zeros(())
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

    kx_c = kx - kx.mean(dim=0, keepdim=True) - kx.mean(dim=1, keepdim=True) + kx.mean()
    ky_c = ky - ky.mean(dim=0, keepdim=True) - ky.mean(dim=1, keepdim=True) + ky.mean()
    return ((kx_c * ky_c).sum() / max((n - 1) ** 2, 1)).clamp(min=0.0)


def linear_ortho_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """FP32 linear cross-covariance orthogonality ablation baseline."""
    x_flat = x.float().reshape(-1, x.size(-1))
    y_flat = y.float().reshape(-1, y.size(-1))
    x_c = x_flat - x_flat.mean(dim=0, keepdim=True)
    y_c = y_flat - y_flat.mean(dim=0, keepdim=True)
    cov = (x_c.T @ y_c) / max(x_flat.size(0) - 1, 1)
    return cov.pow(2).mean()


def sigreg_loss(z: torch.Tensor, num_slices: int = 32) -> torch.Tensor:
    """FP32 Sketched Isotropic Gaussian Regularization (SIGReg)."""
    z_flat = z.float().reshape(-1, z.size(-1))
    z_flat = F.layer_norm(z_flat, (z_flat.size(-1),))
    d = z_flat.size(-1)
    dirs = torch.randn(d, num_slices, device=z.device, dtype=torch.float32)
    dirs = F.normalize(dirs, dim=0)
    proj = z_flat @ dirs  # [N, S]

    t_grid = torch.linspace(-2.0, 2.0, 9, device=z.device, dtype=torch.float32).view(1, 1, -1)
    phase = proj.unsqueeze(-1) * t_grid
    ecf_real = torch.cos(phase).mean(dim=0)
    ecf_imag = torch.sin(phase).mean(dim=0)
    target_real = torch.exp(-0.5 * t_grid.squeeze(0).pow(2))
    return (ecf_real - target_real).pow(2).mean() + ecf_imag.pow(2).mean()
