"""v0.1.0 PyTorch Pretraining Entry for Duplex-JEPA (DDP + BF16 AMP + GPU Online Mixer).

Supports:
- Warm-starting from pretrained causal encoder checkpoint (via env var or CLI arg)
- Frozen specialist teachers (pretrained for target/other + SED teacher for events)
- Ablation switches: teacher_mode, action_mode, future_mode, indep_mode
- `--synthetic-smoke-test` mode to verify full forward/backward/EMA/checkpointing without data
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from .config import DuplexJEPAConfig
from .gpu_mixer import GPUOnlineAcousticMixer
from .losses import (
    build_vap_targets_from_vad,
    linear_ortho_loss,
    rbf_hsic_loss,
    sigreg_loss,
    teacher_align_loss,
    vap_loss,
    wta_future_loss,
)
from .model import DuplexJEPA, EMATargetEncoder


class FrozenTeacherStub(nn.Module):
    """Interface wrapper for frozen pretrained & frozen SED (BEATs/EAT) teachers.

    In full training, replace `encode_speech` and `encode_events` with loaded frozen
    pretrained causal encoder and frozen BEATs/EAT checkpoints.
    """

    def __init__(self, n_mels: int, d_speech: int, d_events: int) -> None:
        super().__init__()
        self.speech_enc = nn.Conv1d(n_mels, d_speech, kernel_size=8, stride=8)
        self.events_enc = nn.Conv1d(n_mels, d_events, kernel_size=8, stride=8)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def encode_speech(self, mel: torch.Tensor) -> torch.Tensor:
        return self.speech_enc(mel.transpose(1, 2)).transpose(1, 2)

    @torch.no_grad()
    def encode_events(self, mel: torch.Tensor) -> torch.Tensor:
        return self.events_enc(mel.transpose(1, 2)).transpose(1, 2)


def cosine_ema_momentum(step: int, total_steps: int, m_start: float, m_end: float) -> float:
    progress = min(max(step / max(total_steps, 1), 0.0), 1.0)
    return m_end - (m_end - m_start) * 0.5 * (1.0 + math.cos(math.pi * progress))


def setup_distributed() -> tuple[int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(device)
        return rank, world_size, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, device


def train_step(
    model: nn.Module,
    raw_model: DuplexJEPA,
    ema_teacher: EMATargetEncoder | None,
    frozen_teachers: FrozenTeacherStub,
    mixer: GPUOnlineAcousticMixer,
    cfg: DuplexJEPAConfig,
    batch_wavs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    use_amp: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    x_clean, x_other, x_ev, a_wav_ref = batch_wavs
    mixed = mixer(x_clean, x_other, x_ev, a_wav_ref)

    # 50% speaker embedding dropout for cold-start robustness
    b = x_clean.size(0)
    e_spk = torch.randn(b, cfg.spk_embed_dim, device=x_clean.device)
    drop_mask = (torch.rand(b, 1, device=x_clean.device) < 0.5).float()
    e_spk = e_spk * (1.0 - drop_mask)

    amp_dtype = torch.bfloat16 if (use_amp and x_clean.is_cuda) else torch.float32
    with torch.autocast(device_type=x_clean.device.type, dtype=amp_dtype, enabled=use_amp):
        out = model(
            mel_mic=mixed["mel_mic"],
            mel_tts_ref=mixed["mel_tts_ref"],
            a_sem_vec=mixed["a_sem_vec"],
            e_spk=e_spk,
            run_predictor=True,
        )

        # 1. Current-frame privileged teacher alignment (L_align)
        loss_align = x_clean.new_zeros(())
        if cfg.teacher_mode in ("frozen_ema", "sigreg"):
            y_target = frozen_teachers.encode_speech(mixed["mel_clean"])
            y_other = frozen_teachers.encode_speech(mixed["mel_other"])
            y_events = frozen_teachers.encode_events(mixed["mel_ev"])
            t_min = min(out["z_target"].size(1), y_target.size(1), y_events.size(1))
            loss_align = (
                teacher_align_loss(out["z_target"][:, :t_min], y_target[:, :t_min])
                + teacher_align_loss(out["z_events"][:, :t_min], y_events[:, :t_min])
                + 0.5 * teacher_align_loss(out["z_other_aligned"][:, :t_min], y_other[:, :t_min])
            )

        # 2. Future latent prediction (L_future)
        loss_future = x_clean.new_zeros(())
        if cfg.future_mode in ("l1", "wta", "wta_vap"):
            if ema_teacher is not None and cfg.teacher_mode in ("frozen_ema", "pure_ema"):
                fut_target = ema_teacher(mixed["mel_mic"], mixed["mel_tts_ref"])
            else:
                fut_target = torch.cat([out["z_target"].detach(), out["z_events"].detach()], dim=-1)
            loss_future = wta_future_loss(
                out["future_preds"], out["future_pi"], fut_target, mode=cfg.future_mode
            )

        # 3. VAP auxiliary future voice activity projection (L_VAP)
        loss_vap = x_clean.new_zeros(())
        if cfg.future_mode in ("vap", "wta_vap"):
            vap_targets = build_vap_targets_from_vad(mixed["user_vad_80ms"], mixed["ai_vad_80ms"])
            t_v = min(out["vap_logits"].size(1), vap_targets.size(1))
            loss_vap = vap_loss(out["vap_logits"][:, :t_v], vap_targets[:, :t_v])

        # 4. Anti-collapse SIGReg regularization (L_reg)
        loss_reg = x_clean.new_zeros(())
        if cfg.teacher_mode == "sigreg" or cfg.lambda_reg > 0:
            loss_reg = sigreg_loss(out["z_target"]) + sigreg_loss(out["z_events"])

        # 5. Cross-branch nonlinear independence (L_indep)
        loss_indep = x_clean.new_zeros(())
        if cfg.indep_mode == "hsic":
            loss_indep = rbf_hsic_loss(out["z_target"], out["z_events"]) + rbf_hsic_loss(
                out["z_target"], out["z_other"]
            )
        elif cfg.indep_mode == "ortho":
            loss_indep = linear_ortho_loss(out["z_target"], out["z_events"]) + linear_ortho_loss(
                out["z_target"], out["z_other"]
            )

        total_loss = (
            loss_align
            + cfg.lambda_future * loss_future
            + cfg.lambda_vap * loss_vap
            + cfg.lambda_reg * loss_reg
            + cfg.lambda_indep * loss_indep
        )

    logs = {
        "loss_total": float(total_loss.detach().item()),
        "loss_align": float(loss_align.detach().item()),
        "loss_future": float(loss_future.detach().item()),
        "loss_vap": float(loss_vap.detach().item()),
        "loss_reg": float(loss_reg.detach().item()),
        "loss_indep": float(loss_indep.detach().item()),
    }
    return total_loss, logs


def main() -> None:
    parser = argparse.ArgumentParser(description="Duplex-JEPA v0.1.0 Pretraining")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--init-ckpt", type=str, default=os.environ.get("INIT_ENCODER_CKPT", ""))
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("DUPLEX_JEPA_OUT_DIR", "./runs/m1")))
    parser.add_argument("--synthetic-smoke-test", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=3)
    args = parser.parse_args()

    rank, world_size, device = setup_distributed()
    cfg = DuplexJEPAConfig.tiny_smoke() if args.synthetic_smoke_test else DuplexJEPAConfig.from_yaml(args.config)

    raw_model = DuplexJEPA(cfg).to(device)
    if args.init_ckpt and Path(args.init_ckpt).exists():
        missing, unexpected = raw_model.load_pretrained_weights(args.init_ckpt)
        if rank == 0:
            print(f"[Init] Warm-started from pretrained ckpt (missing={len(missing)}, unexpected={len(unexpected)})")

    ema_teacher = (
        EMATargetEncoder(raw_model).to(device) if cfg.teacher_mode in ("frozen_ema", "pure_ema") else None
    )
    frozen_teachers = FrozenTeacherStub(cfg.n_mels, cfg.d_model, cfg.events_dim).to(device)
    mixer = GPUOnlineAcousticMixer(sr=cfg.sample_rate, n_mels=cfg.n_mels).to(device)

    model: nn.Module = DDP(raw_model, device_ids=[device.index]) if world_size > 1 and device.type == "cuda" else raw_model
    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    total_steps = args.smoke_steps if args.synthetic_smoke_test else cfg.max_steps
    bsz = 2 if args.synthetic_smoke_test else cfg.batch_size
    wav_len = int(3.2 * cfg.sample_rate)  # 3.2s = 40 frames @ 80ms = 20 chunks @ 160ms

    if rank == 0:
        n_params = sum(p.numel() for p in raw_model.parameters()) / 1e6
        print(f"[Duplex-JEPA] preset={cfg.model_preset}, params={n_params:.2f}M, device={device}, world_size={world_size}")

    for step in range(1, total_steps + 1):
        # Synthetic batch generator for smoke test (replace with public WebDataset/DataLoader in full run)
        batch_wavs = tuple(torch.randn(bsz, wav_len, device=device) * 0.1 for _ in range(4))
        optimizer.zero_grad(set_to_none=True)
        loss, logs = train_step(
            model=model,
            raw_model=raw_model,
            ema_teacher=ema_teacher,
            frozen_teachers=frozen_teachers,
            mixer=mixer,
            cfg=cfg,
            batch_wavs=batch_wavs,
            use_amp=(device.type == "cuda"),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip)
        optimizer.step()

        if ema_teacher is not None:
            m = cosine_ema_momentum(step, total_steps, cfg.ema_momentum_start, cfg.ema_momentum_end)
            ema_teacher.update(raw_model, momentum=m)

        if rank == 0:
            print(f"step={step}/{total_steps} | " + " ".join(f"{k}={v:.4f}" for k, v in logs.items()))

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_file = args.out_dir / "duplex_jepa_latest.pt"
        torch.save({"model": raw_model.state_dict(), "config": cfg.__dict__}, ckpt_file)
        print(f"[Saved] {ckpt_file}")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
