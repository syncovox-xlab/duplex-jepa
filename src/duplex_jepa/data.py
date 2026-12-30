"""High-throughput public-dataset streaming IterableDataset for Duplex-JEPA (v0.1.0).

Supports:
- JSONL manifests (`{"audio_path": ...}`), `.tar` WebDataset shards, and audio directory lists
- Multi-worker + multi-GPU DDP deterministic sharding
- Real RIR waveform pool (e.g., OpenSLR SLR28 RIRS_NOISES) peak-aligned for GPU FFTConv
- Cold-start disambiguation curriculum:
    * 70% staggered interferer onset (0.4-1.6s after target) -> teaches "first stable speaker" rule
    * 30% simultaneous overlap (target near-field higher SNR vs interferer far-field lower SNR)
    * 40% silent playback (`pb=0`, zero `a_wav_ref`) vs 60% active playback (`pb=1`)
"""

from __future__ import annotations

import io
import json
import os
import random
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
import torch.distributed as dist
from torch.utils.data import IterableDataset, get_worker_info


AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg")


def load_audio_16k_mono(path_or_bytes: str | Path | bytes, target_sr: int = 16000) -> np.ndarray | None:
    """Decode audio file or bytes into 16kHz mono float32 numpy array."""
    try:
        if isinstance(path_or_bytes, bytes):
            wav, sr = sf.read(io.BytesIO(path_or_bytes), dtype="float32", always_2d=False)
        else:
            p_str = str(path_or_bytes)
            try:
                wav, sr = sf.read(p_str, dtype="float32", always_2d=False)
            except Exception:
                import torchaudio

                t_wav, sr = torchaudio.load(p_str)
                wav = t_wav.mean(dim=0).numpy().astype(np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != target_sr:
            wav = resample_poly(wav, target_sr, sr).astype(np.float32)
        return np.ascontiguousarray(wav, dtype=np.float32)
    except Exception:
        return None


def read_jsonl_paths(manifest_path: str | Path, max_items: int = 0) -> list[str]:
    p = Path(manifest_path)
    if not p.exists():
        return []
    paths: list[str] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                if row.get("is_valid", True) is False:
                    continue
                ap = row.get("audio_path") or row.get("wav") or row.get("path")
                if ap:
                    paths.append(str(ap))
                    if 0 < max_items <= len(paths):
                        break
            except Exception:
                continue
    return paths


def fit_clip_length(wav: np.ndarray, target_len: int, rng: random.Random) -> np.ndarray:
    """Random-crop or loop/zero-pad waveform to exact `target_len` samples."""
    n = len(wav)
    if n >= target_len:
        start = rng.randint(0, n - target_len) if n > target_len else 0
        out = wav[start : start + target_len]
    else:
        out = np.zeros(target_len, dtype=np.float32)
        offset = rng.randint(0, min(target_len - n, 3200))
        out[offset : offset + n] = wav
    peak = float(np.max(np.abs(out)))
    if peak > 1e-4:
        out = out * (0.5 / peak)
    return out.astype(np.float32)


def align_rir_direct_path(rir: np.ndarray, target_len: int = 4096) -> np.ndarray:
    """Align RIR peak to sample 0 (zero algorithmic delay) and normalize energy."""
    if rir.size == 0:
        out = np.zeros(target_len, dtype=np.float32)
        out[0] = 1.0
        return out
    peak_idx = int(np.argmax(np.abs(rir)))
    trimmed = rir[peak_idx : peak_idx + target_len]
    if len(trimmed) < target_len:
        trimmed = np.pad(trimmed, (0, target_len - len(trimmed)))
    norm = float(np.linalg.norm(trimmed))
    if norm > 1e-8:
        trimmed = trimmed / norm
    else:
        trimmed[0] = 1.0
    return trimmed.astype(np.float32)


class PublicAcousticStreamDataset(IterableDataset):
    """Infinite multi-stem audio stream from public JSONL manifests and/or WebDataset .tar shards."""

    def __init__(
        self,
        speech_manifest: str | Path,
        events_manifest: str | Path,
        rirs_manifest: str | Path | None = None,
        speech_tars: list[str | Path] | None = None,
        clip_sec: float = 4.8,
        sample_rate: int = 16000,
        rir_len: int = 4096,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self.speech_paths = read_jsonl_paths(speech_manifest)
        self.event_paths = read_jsonl_paths(events_manifest)
        self.rir_paths = read_jsonl_paths(rirs_manifest) if rirs_manifest else []
        self.speech_tars = [Path(p) for p in (speech_tars or []) if Path(p).exists()]
        self.clip_len = int(round(clip_sec * sample_rate))
        self.sample_rate = sample_rate
        self.rir_len = rir_len
        self.seed = seed

        if not self.speech_paths and not self.speech_tars:
            raise ValueError(f"No speech files found in {speech_manifest} or speech_tars")
        if not self.event_paths:
            raise ValueError(f"No event files found in {events_manifest}")

    def _worker_rng(self) -> tuple[random.Random, int, int]:
        rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
        world = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        wi = get_worker_info()
        w_id = wi.id if wi is not None else 0
        n_w = wi.num_workers if wi is not None else 1
        global_worker = rank * n_w + w_id
        total_workers = world * n_w
        rng = random.Random(self.seed + global_worker * 7919 + os.getpid())
        return rng, global_worker, total_workers

    def _sample_valid_wav(self, pool: list[str], rng: random.Random, min_samples: int = 3200) -> np.ndarray:
        for _ in range(16):
            p = rng.choice(pool)
            w = load_audio_16k_mono(p, self.sample_rate)
            if w is not None and len(w) >= min_samples and float(np.sqrt(np.mean(w * w))) > 1e-4:
                return w
        # Safe fallback if corrupt file hit repeatedly
        t = np.arange(self.clip_len, dtype=np.float32) / self.sample_rate
        return (0.05 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)

    def _sample_rir(self, rng: random.Random) -> np.ndarray | None:
        if not self.rir_paths:
            return None
        for _ in range(8):
            w = load_audio_16k_mono(rng.choice(self.rir_paths), self.sample_rate)
            if w is not None and len(w) >= 64:
                return align_rir_direct_path(w, self.rir_len)
        return None

    def _tar_speech_generator(self, rng: random.Random):
        tars = list(self.speech_tars)
        while True:
            rng.shuffle(tars)
            for tp in tars:
                try:
                    with tarfile.open(str(tp), "r|*") as tf:
                        for m in tf:
                            if not m.isfile() or not m.name.lower().endswith(AUDIO_EXTS):
                                continue
                            fobj = tf.extractfile(m)
                            if fobj is None:
                                continue
                            w = load_audio_16k_mono(fobj.read(), self.sample_rate)
                            if w is not None and len(w) >= 4800 and float(np.sqrt(np.mean(w * w))) > 1e-4:
                                yield w
                except Exception:
                    continue

    def __iter__(self):
        rng, global_w, total_w = self._worker_rng()
        speech_shard = self.speech_paths[global_w::total_w] or self.speech_paths
        tar_gen = self._tar_speech_generator(rng) if self.speech_tars else None

        def next_speech() -> np.ndarray:
            if tar_gen is not None and (not speech_shard or rng.random() < 0.5):
                return next(tar_gen)
            return self._sample_valid_wav(speech_shard, rng, min_samples=4800)

        while True:
            x_clean = fit_clip_length(next_speech(), self.clip_len, rng)
            x_other = fit_clip_length(next_speech(), self.clip_len, rng)
            x_ev = fit_clip_length(self._sample_valid_wav(self.event_paths, rng, min_samples=1600), self.clip_len, rng)

            # Enforce "first stable speaker" cold-start disambiguation 70% of the time
            if rng.random() < 0.70:
                delay_other = rng.randint(int(0.4 * self.sample_rate), int(1.6 * self.sample_rate))
                if delay_other < self.clip_len:
                    shifted = np.zeros_like(x_other)
                    shifted[delay_other:] = x_other[: self.clip_len - delay_other]
                    x_other = shifted

            # 25% probability of clean-only target (zero interferer) so model preserves clean fidelity
            if rng.random() < 0.25:
                x_other = np.zeros_like(x_other)

            # 60% active TTS playback (`pb=1`), 40% silent playback (`pb=0`)
            if rng.random() < 0.60:
                a_wav_ref = fit_clip_length(next_speech(), self.clip_len, rng)
            else:
                a_wav_ref = np.zeros(self.clip_len, dtype=np.float32)

            item: dict[str, Any] = {
                "x_clean": torch.from_numpy(x_clean),
                "x_other": torch.from_numpy(x_other),
                "x_ev": torch.from_numpy(x_ev),
                "a_wav_ref": torch.from_numpy(a_wav_ref),
            }
            if self.rir_paths:
                r1 = self._sample_rir(rng)
                r2 = self._sample_rir(rng)
                r3 = self._sample_rir(rng)
                if r1 is not None and r2 is not None and r3 is not None:
                    item["rirs"] = torch.from_numpy(np.stack([r1, r2, r3], axis=0))
            yield item


def collate_acoustic_batch(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor | None]:
    x_clean = torch.stack([b["x_clean"] for b in batch], dim=0)
    x_other = torch.stack([b["x_other"] for b in batch], dim=0)
    x_ev = torch.stack([b["x_ev"] for b in batch], dim=0)
    a_wav_ref = torch.stack([b["a_wav_ref"] for b in batch], dim=0)
    rirs = None
    if all("rirs" in b for b in batch):
        # Shape [3*B, L] matching GPUOnlineAcousticMixer.forward(external_rirs)
        r_target = torch.stack([b["rirs"][0] for b in batch], dim=0)
        r_other = torch.stack([b["rirs"][1] for b in batch], dim=0)
        r_echo = torch.stack([b["rirs"][2] for b in batch], dim=0)
        rirs = torch.cat([r_target, r_other, r_echo], dim=0)
    return {
        "x_clean": x_clean,
        "x_other": x_other,
        "x_ev": x_ev,
        "a_wav_ref": a_wav_ref,
        "rirs": rirs,
    }
