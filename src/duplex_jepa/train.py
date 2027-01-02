"""Pretraining entry for Duplex-JEPA (DDP + BF16 AMP + Public Streaming DataLoader + Real Teachers)."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from .config import DuplexJEPAConfig
from .data import PublicAcousticStreamDataset, collate_acoustic_batch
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
from .modules import AudioTowerBackbone
from .speaker_teacher import FrozenWeSpeakerEncoder


class FrozenTeachers(nn.Module):
    """Frozen specialist teachers:
    1) Speech teacher (`AudioTowerBackbone` loaded from pretrained checkpoint -> 2048D @ 80ms)
    2) Acoustic Event / SED teacher:
       - Supports Apache-2.0 `Qwen2AudioEncoder` (`audio_tower.*` safetensors, AudioSet/FSD50K pretrained)
         with fast arbitrary-length slicing (`39x` faster than 30s padding) -> pooled to 80ms -> 768D;
       - Or HuggingFace `ASTModel` directory -> pooled to 80ms -> 768D;
       - Falls back to deterministic orthogonal spectral-temporal conv stub for offline smoke tests.
    """

    def __init__(
        self,
        cfg: DuplexJEPAConfig,
        speech_ckpt: str = "",
        sed_ckpt: str = "",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.speech_tower = AudioTowerBackbone(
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
            is_bidirectional=True,
        )
        self.speech_loaded = 0
        if speech_ckpt and Path(speech_ckpt).exists():
            self.speech_loaded = self._load_speech_tower(Path(speech_ckpt))

        self.sed_mode = "orthogonal_stub"
        self.qwen2_sed_enc: nn.Module | None = None
        self.ast_sed_enc: nn.Module | None = None
        self.sed_proj: nn.Linear | None = None
        self.events_enc: nn.Sequential | None = None

        if sed_ckpt and Path(sed_ckpt).exists():
            self._load_sed_teacher(Path(sed_ckpt), cfg.events_dim)

        if self.sed_mode == "orthogonal_stub":
            self.events_enc = nn.Sequential(
                nn.Conv1d(cfg.n_mels, cfg.events_dim, kernel_size=8, stride=8, bias=False),
                nn.GELU(),
                nn.Conv1d(cfg.events_dim, cfg.events_dim, kernel_size=3, padding=0, bias=False),
            )
            gen = torch.Generator().manual_seed(2026)
            w0 = torch.empty_like(self.events_enc[0].weight)
            w2 = torch.empty_like(self.events_enc[2].weight)
            nn.init.orthogonal_(w0, generator=gen)
            nn.init.orthogonal_(w2, generator=gen)
            self.events_enc[0].weight.data.copy_(w0)
            self.events_enc[2].weight.data.copy_(w2)

        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def _load_speech_tower(self, p: Path) -> int:
        tower_sd = self.speech_tower.state_dict()
        if p.is_dir():
            from safetensors import safe_open

            extracted = {}
            for sf_file in sorted(p.glob("*.safetensors")):
                with safe_open(str(sf_file), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        if k.startswith("thinker.audio_tower."):
                            sk = k[len("thinker.audio_tower.") :]
                            if sk in tower_sd:
                                extracted[sk] = f.get_tensor(k)
            self.speech_tower.load_state_dict(extracted, strict=False)
            return len(extracted)

        raw = torch.load(str(p), map_location="cpu", weights_only=False)
        cand = raw["audio_tower"] if isinstance(raw, dict) and "audio_tower" in raw else raw
        filtered = {k: v for k, v in cand.items() if k in tower_sd and tower_sd[k].shape == v.shape}
        self.speech_tower.load_state_dict(filtered, strict=False)
        return len(filtered)

    def _load_sed_teacher(self, p: Path, events_dim: int) -> None:
        from transformers import AutoConfig

        acfg = AutoConfig.from_pretrained(str(p), local_files_only=True)
        model_type = getattr(acfg, "model_type", "")

        if model_type == "qwen2_audio" or hasattr(acfg, "audio_config"):
            from safetensors import safe_open
            from transformers.models.qwen2_audio.modeling_qwen2_audio import Qwen2AudioEncoder

            audio_cfg = acfg.audio_config
            enc = Qwen2AudioEncoder(audio_cfg)
            sd = enc.state_dict()
            extracted = {}
            for sf_file in sorted(p.glob("*.safetensors")):
                with safe_open(str(sf_file), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        if k.startswith("audio_tower."):
                            sk = k[len("audio_tower.") :]
                            if sk in sd:
                                extracted[sk] = f.get_tensor(k)
            enc.load_state_dict(extracted, strict=False)
            self.qwen2_sed_enc = enc.to(dtype=torch.bfloat16)
            in_d = int(audio_cfg.d_model)
            self.sed_proj = nn.Linear(in_d, events_dim, bias=False)
            gen = torch.Generator().manual_seed(2026)
            nn.init.orthogonal_(self.sed_proj.weight, generator=gen)
            self.sed_mode = f"qwen2_audio_encoder({len(extracted)}/{len(sd)})"
        elif model_type == "audio-spectrogram-transformer":
            from transformers import ASTModel

            ast = ASTModel.from_pretrained(str(p), local_files_only=True)
            self.ast_sed_enc = ast.to(dtype=torch.bfloat16)
            in_d = int(ast.config.hidden_size)
            if in_d != events_dim:
                self.sed_proj = nn.Linear(in_d, events_dim, bias=False)
                gen = torch.Generator().manual_seed(2026)
                nn.init.orthogonal_(self.sed_proj.weight, generator=gen)
            self.sed_mode = "ast_audioset"

    @torch.no_grad()
    def encode_speech(self, mel: torch.Tensor) -> torch.Tensor:
        # Bidirectional or chunk-causal clean speech teacher -> [B, T_80, 2048]
        x, _ = self.speech_tower.forward_stem(mel)
        for layer in self.speech_tower.layers:
            x, _ = layer(x)
        return self.speech_tower.project_to_lm(self.speech_tower.ln_post(x))

    @torch.no_grad()
    def encode_events(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: [B, T_10, 128] -> output: [B, T_80, events_dim]
        t_80 = mel.size(1) // 8
        if self.qwen2_sed_enc is not None:
            enc = self.qwen2_sed_enc
            feat = mel.transpose(1, 2).to(dtype=enc.conv1.weight.dtype)  # [B, 128, T_10]
            h = F.gelu(enc.conv1(feat))
            h = F.gelu(enc.conv2(h)).permute(0, 2, 1)  # [B, T_10 // 2, 1280]
            pos = enc.embed_positions.weight[: h.size(1)].unsqueeze(0).to(h.dtype)
            h = h + pos
            for layer in enc.layers:
                h = layer(h, None, layer_head_mask=None)[0]
            h = enc.avg_pooler(h.permute(0, 2, 1)).permute(0, 2, 1)  # [B, T_10 // 4, 1280] (40ms)
            h = enc.layer_norm(h)
            # Pool 40ms -> 80ms grid to align 1-to-1 with Duplex-JEPA backbone frames
            h_80 = F.avg_pool1d(h.float().transpose(1, 2), kernel_size=2, stride=2).transpose(1, 2)
            if h_80.size(1) != t_80 and t_80 > 0:
                h_80 = F.interpolate(h_80.transpose(1, 2), size=t_80, mode="linear", align_corners=False).transpose(1, 2)
            assert self.sed_proj is not None
            return self.sed_proj(h_80)

        if self.ast_sed_enc is not None:
            ast_in = mel.to(dtype=next(self.ast_sed_enc.parameters()).dtype)
            out = self.ast_sed_enc(ast_in).last_hidden_state[:, 2:, :].float()
            h_80 = F.interpolate(out.transpose(1, 2), size=max(t_80, 1), mode="linear", align_corners=False).transpose(1, 2)
            return self.sed_proj(h_80) if self.sed_proj is not None else h_80

        assert self.events_enc is not None
        h = self.events_enc[0](mel.transpose(1, 2))
        h = self.events_enc[1](h)
        h = self.events_enc[2](F.pad(h, (2, 0)))
        return h.transpose(1, 2)


def cosine_ema_momentum(step: int, total_steps: int, m_start: float, m_end: float) -> float:
    progress = min(max(step / max(total_steps, 1), 0.0), 1.0)
    return m_end - (m_end - m_start) * 0.5 * (1.0 + math.cos(math.pi * progress))


def cosine_warmup_lr(step: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr_ratio: float = 0.1) -> float:
    if step <= warmup_steps and warmup_steps > 0:
        return base_lr * (step / warmup_steps)
    progress = min(max((step - warmup_steps) / max(total_steps - warmup_steps, 1), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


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
    frozen_teachers: FrozenTeachers,
    mixer: GPUOnlineAcousticMixer,
    cfg: DuplexJEPAConfig,
    batch_wavs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    use_amp: bool,
    external_rirs: torch.Tensor | None = None,
    speaker_teacher: FrozenWeSpeakerEncoder | None = None,
    x_enroll: torch.Tensor | None = None,
    has_real_vap: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    x_clean, x_other, x_ev, a_wav_ref = batch_wavs
    mixed = mixer(x_clean, x_other, x_ev, a_wav_ref, external_rirs=external_rirs)

    b = x_clean.size(0)
    if speaker_teacher is not None and speaker_teacher.loaded_keys > 0 and x_enroll is not None:
        e_spk = speaker_teacher(x_enroll)
    else:
        e_spk = F.normalize(torch.randn(b, cfg.spk_embed_dim, device=x_clean.device), dim=-1)
    spk_drop_mask = (torch.rand(b, 1, device=x_clean.device) < 0.5).float()

    amp_dtype = torch.bfloat16 if (use_amp and x_clean.is_cuda) else torch.float32
    with torch.autocast(device_type=x_clean.device.type, dtype=amp_dtype, enabled=use_amp):
        out = model(
            mel_mic=mixed["mel_mic"],
            mel_tts_ref=mixed["mel_tts_ref"],
            a_sem_vec=mixed["a_sem_vec"],
            e_spk=e_spk,
            spk_drop_mask=spk_drop_mask,
            run_predictor=True,
        )

        y_target = frozen_teachers.encode_speech(mixed["mel_clean"])
        y_other = frozen_teachers.encode_speech(mixed["mel_other"])
        y_events = frozen_teachers.encode_events(mixed["mel_ev"])

        loss_align = x_clean.new_zeros(())
        if cfg.teacher_mode in ("frozen_ema", "sigreg"):
            t_min = min(out["z_target"].size(1), y_target.size(1), y_events.size(1))
            loss_align = (
                teacher_align_loss(out["z_target"][:, :t_min], y_target[:, :t_min])
                + teacher_align_loss(out["z_events"][:, :t_min], y_events[:, :t_min])
                + 0.5 * teacher_align_loss(out["z_other_aligned"][:, :t_min], y_other[:, :t_min])
            )

        loss_future = x_clean.new_zeros(())
        if cfg.future_mode in ("l1", "wta", "wta_vap"):
            if ema_teacher is not None and cfg.teacher_mode in ("frozen_ema", "pure_ema"):
                fut_target = ema_teacher(mixed["mel_mic"], mixed["mel_tts_ref"], e_spk=e_spk, spk_drop_mask=spk_drop_mask)
            else:
                fut_target = torch.cat(
                    [out["z_target"].detach().float(), out["z_events"].detach().float()], dim=-1
                )
            loss_future = wta_future_loss(
                out["future_preds"], out["future_pi"], fut_target, mode=cfg.future_mode
            )

        loss_vap = x_clean.new_zeros(())
        if cfg.future_mode in ("vap", "wta_vap"):
            vap_targets = build_vap_targets_from_vad(mixed["user_vad_80ms"], mixed["ai_vad_80ms"])
            t_v = min(out["vap_logits"].size(1), vap_targets.size(1))
            if has_real_vap is not None and (has_real_vap > 0.5).any():
                rmask = has_real_vap > 0.5
                loss_vap = vap_loss(out["vap_logits"][rmask, :t_v], vap_targets[rmask, :t_v])
            else:
                loss_vap = vap_loss(out["vap_logits"][:, :t_v], vap_targets[:, :t_v])

        loss_reg = x_clean.new_zeros(())
        if cfg.teacher_mode == "sigreg" or cfg.lambda_reg > 0:
            loss_reg = sigreg_loss(out["z_target"]) + sigreg_loss(out["z_events"])

        loss_indep = x_clean.new_zeros(())
        if cfg.indep_mode == "hsic":
            loss_indep = rbf_hsic_loss(out["z_target"], out["z_events"]) + rbf_hsic_loss(
                out["z_target"], out["z_other"]
            )
        elif cfg.indep_mode == "ortho":
            loss_indep = linear_ortho_loss(out["z_target"], out["z_events"]) + linear_ortho_loss(
                out["z_target"], out["z_other"]
            )

        loss_aux = x_clean.new_zeros(())
        if out["fast_energy_pred"] is not None:
            t_f = min(out["fast_energy_pred"].size(1), mixed["target_energy_10ms"].size(1))
            loss_aux = loss_aux + F.smooth_l1_loss(
                out["fast_energy_pred"][:, :t_f].float(), mixed["target_energy_10ms"][:, :t_f].float()
            )
        if out["z_slow_target_pred"] is not None and out["z_slow_target_pred"].size(1) > 0:
            n_s = out["z_slow_target_pred"].size(1)
            stride = cfg.slow_stride_80ms
            y_slow = y_target[:, : n_s * stride, :].view(b, n_s, stride, -1).mean(dim=2)
            loss_aux = loss_aux + teacher_align_loss(out["z_slow_target_pred"], y_slow)
        spk_seq = F.normalize(out["spk_emb"].float(), dim=-1)
        if spk_seq.size(1) > 1:
            spk_self_consistency = (1.0 - (spk_seq[:, 1:] * spk_seq[:, :-1].detach()).sum(dim=-1)).mean()
            loss_aux = loss_aux + spk_self_consistency + 0.1 * sigreg_loss(out["spk_emb"])

        total_loss = (
            loss_align
            + cfg.lambda_future * loss_future
            + cfg.lambda_vap * loss_vap
            + cfg.lambda_reg * loss_reg
            + cfg.lambda_indep * loss_indep
            + cfg.lambda_aux_scales * loss_aux
        )

    logs = {
        "loss_total": float(total_loss.detach().item()),
        "loss_align": float(loss_align.detach().item()),
        "loss_future": float(loss_future.detach().item()),
        "loss_vap": float(loss_vap.detach().item()),
        "loss_reg": float(loss_reg.detach().item()),
        "loss_indep": float(loss_indep.detach().item()),
        "loss_aux": float(loss_aux.detach().item()),
    }
    return total_loss, logs


def build_real_dataloader(
    data_dir: Path,
    cfg: DuplexJEPAConfig,
    clip_sec: float,
    num_workers: int,
) -> DataLoader:
    speech_m = data_dir / "speech_train.jsonl"
    events_m = data_dir / "events_train.jsonl"
    rirs_m = data_dir / "rirs_train.jsonl"
    diag_m = data_dir / "duplex_dialogues_train.jsonl"
    tars = sorted(data_dir.glob("*.tar"))
    ds = PublicAcousticStreamDataset(
        speech_manifest=speech_m,
        events_manifest=events_m,
        rirs_manifest=rirs_m if rirs_m.exists() else None,
        dialogues_manifest=diag_m if diag_m.exists() else None,
        speech_tars=tars,
        clip_sec=clip_sec,
        sample_rate=cfg.sample_rate,
    )
    return DataLoader(
        ds,
        batch_size=cfg.batch_size,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_acoustic_batch,
        prefetch_factor=2 if num_workers > 0 else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Duplex-JEPA v0.1.0 Pretraining")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=str, default=os.environ.get("DUPLEX_JEPA_DATA_DIR", ""))
    parser.add_argument("--init-ckpt", type=str, default=os.environ.get("INIT_ENCODER_CKPT", ""))
    parser.add_argument("--sed-teacher-ckpt", type=str, default=os.environ.get("SED_TEACHER_CKPT", ""))
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("DUPLEX_JEPA_OUT_DIR", "./runs/exp")))
    parser.add_argument("--max-steps", type=int, default=0, help="Override config max_steps if > 0")
    parser.add_argument("--batch-size", type=int, default=0, help="Override config batch_size if > 0")
    parser.add_argument("--clip-sec", type=float, default=4.8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--speaker-ckpt", type=str, default=os.environ.get("SPEAKER_TEACHER_CKPT", ""))
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--synthetic-smoke-test", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=3)
    args = parser.parse_args()

    rank, world_size, device = setup_distributed()
    cfg = DuplexJEPAConfig.tiny_smoke() if args.synthetic_smoke_test else DuplexJEPAConfig.from_yaml(args.config)
    if args.max_steps > 0:
        cfg.max_steps = args.max_steps
    if args.batch_size > 0:
        cfg.batch_size = args.batch_size

    raw_model = DuplexJEPA(cfg).to(device)
    if args.init_ckpt and Path(args.init_ckpt).exists():
        info = raw_model.load_pretrained_weights(args.init_ckpt)
        if rank == 0:
            print(f"[Init] Student warm-started from pretrained encoder: matched={info['matched']}/{info['total_tower_params']}", flush=True)

    ema_teacher = (
        EMATargetEncoder(raw_model).to(device) if cfg.teacher_mode in ("frozen_ema", "pure_ema") else None
    )
    frozen_teachers = FrozenTeachers(
        cfg, speech_ckpt=args.init_ckpt, sed_ckpt=args.sed_teacher_ckpt
    ).to(device)
    speaker_teacher = (
        FrozenWeSpeakerEncoder(ckpt_path=args.speaker_ckpt, out_dim=cfg.spk_embed_dim, sample_rate=cfg.sample_rate).to(device)
        if args.speaker_ckpt
        else None
    )
    mixer = GPUOnlineAcousticMixer(sr=cfg.sample_rate, n_mels=cfg.n_mels).to(device)

    model: nn.Module = DDP(raw_model, device_ids=[device.index]) if world_size > 1 and device.type == "cuda" else raw_model
    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    total_steps = args.smoke_steps if args.synthetic_smoke_test else cfg.max_steps
    use_real_data = (not args.synthetic_smoke_test) and bool(args.data_dir) and Path(args.data_dir).exists()

    data_iter = None
    if use_real_data:
        loader = build_real_dataloader(Path(args.data_dir), cfg, args.clip_sec, args.num_workers)
        data_iter = iter(loader)

    if rank == 0:
        n_params = sum(p.numel() for p in raw_model.parameters()) / 1e6
        print(
            json.dumps(
                {
                    "event": "train_start",
                    "preset": cfg.model_preset,
                    "trainable_params_M": round(n_params, 2),
                    "speech_teacher_loaded": frozen_teachers.speech_loaded,
                    "sed_teacher_mode": frozen_teachers.sed_mode,
                    "speech_teacher_bidirectional": frozen_teachers.speech_tower.is_bidirectional,
                    "speaker_teacher_loaded": speaker_teacher.loaded_keys if speaker_teacher is not None else 0,
                    "grad_accum": args.grad_accum,
                    "real_data": use_real_data,
                    "device": str(device),
                    "world_size": world_size,
                    "total_steps": total_steps,
                }
            ),
            flush=True,
        )

    start_step = 1
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ck["model"], strict=True)
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        if ema_teacher is not None and "ema_teacher" in ck and ck["ema_teacher"] is not None:
            ema_teacher.load_state_dict(ck["ema_teacher"], strict=True)
        start_step = int(ck.get("step", 0)) + 1
        if rank == 0:
            print(json.dumps({"event": "resumed", "from": args.resume, "start_step": start_step}), flush=True)

    wav_len = int(round(args.clip_sec * cfg.sample_rate))
    t0 = time.time()
    grad_accum = max(1, int(args.grad_accum))

    for step in range(start_step, total_steps + 1):
        lr_now = cosine_warmup_lr(step, cfg.warmup_steps, total_steps, cfg.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        accum_logs: dict[str, float] = {}
        for _acc in range(grad_accum):
            if data_iter is not None:
                batch = next(data_iter)
                batch_wavs = (
                    batch["x_clean"].to(device, non_blocking=True),
                    batch["x_other"].to(device, non_blocking=True),
                    batch["x_ev"].to(device, non_blocking=True),
                    batch["a_wav_ref"].to(device, non_blocking=True),
                )
                x_enroll = batch["x_enroll"].to(device, non_blocking=True)
                has_real_vap = batch["has_real_vap"].to(device, non_blocking=True)
                ext_rirs = batch["rirs"].to(device, non_blocking=True) if batch["rirs"] is not None else None
            else:
                bsz = 2 if args.synthetic_smoke_test else cfg.batch_size
                batch_wavs = tuple(torch.randn(bsz, wav_len, device=device) * 0.1 for _ in range(4))
                x_enroll = batch_wavs[0]
                has_real_vap = None
                ext_rirs = None

            loss, logs = train_step(
                model=model,
                raw_model=raw_model,
                ema_teacher=ema_teacher,
                frozen_teachers=frozen_teachers,
                speaker_teacher=speaker_teacher,
                mixer=mixer,
                cfg=cfg,
                batch_wavs=batch_wavs,
                use_amp=(device.type == "cuda"),
                x_enroll=x_enroll,
                has_real_vap=has_real_vap,
                external_rirs=ext_rirs,
            )
            (loss / grad_accum).backward()
            for lk, lv in logs.items():
                accum_logs[lk] = accum_logs.get(lk, 0.0) + lv / grad_accum
        logs = accum_logs
        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip).item())
        optimizer.step()

        if ema_teacher is not None:
            m = cosine_ema_momentum(step, total_steps, cfg.ema_momentum_start, cfg.ema_momentum_end)
            ema_teacher.update(raw_model, momentum=m)

        if rank == 0 and (args.synthetic_smoke_test or step == 1 or step % args.log_every == 0 or step == total_steps):
            logs_out: dict[str, Any] = {
                "step": step,
                "total_steps": total_steps,
                "lr": round(lr_now, 7),
                "grad_norm": round(grad_norm, 4),
                "elapsed_s": round(time.time() - t0, 2),
                **{k: round(v, 4) for k, v in logs.items()},
            }
            print(json.dumps(logs_out), flush=True)

        if rank == 0 and (not args.synthetic_smoke_test) and args.save_every > 0 and (step % args.save_every == 0):
            args.out_dir.mkdir(parents=True, exist_ok=True)
            step_ckpt = args.out_dir / f"duplex_jepa_step_{step}.pt"
            torch.save({"step": step, "model": raw_model.state_dict(), "optimizer": optimizer.state_dict(), "ema_teacher": ema_teacher.state_dict() if ema_teacher is not None else None, "config": cfg.__dict__}, step_ckpt)

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_file = args.out_dir / "duplex_jepa_latest.pt"
        torch.save({"step": total_steps, "model": raw_model.state_dict(), "optimizer": optimizer.state_dict(), "ema_teacher": ema_teacher.state_dict() if ema_teacher is not None else None, "config": cfg.__dict__}, ckpt_file)
        print(f"[Saved] {ckpt_file}", flush=True)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
