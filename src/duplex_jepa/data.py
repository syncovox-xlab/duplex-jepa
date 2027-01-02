"""High-throughput bilingual + real-dialogue streaming IterableDataset for Duplex-JEPA.

Key v0.2.0 hardening upgrades:
- Same-speaker enrollment sampling (`x_enroll`) for real WeSpeaker target-speaker conditioning (`e_spk`)
- Explicit 4-regime full-duplex curriculum:
    * 25% real dual-channel human dialogues (AliMeeting / HCRC Map Task) -> authentic turn-taking VAP (`has_real_vap=1`)
    * 45% multi-source overlap + nonlinear echo + events (70% staggered cold-start / 30% simultaneous)
    * 10% clean-only target speech (preserves clean fidelity)
    * 10% pure-echo / bystander+echo negative clips (`x_clean=0`, teaches echo & bystander rejection)
    * 10% pure non-speech / environmental events negative clips (`x_clean=x_other=a_wav_ref=0`, prevents Track 2 hallucination)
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


def load_audio_16k_mono(
    path_or_bytes: str | Path | bytes,
    target_sr: int = 16000,
    start_s: float | None = None,
    dur_s: float | None = None,
    channel: int | None = None,
) -> np.ndarray | None:
    """Decode audio file (or slice) into 16kHz mono float32 numpy array."""
    try:
        if isinstance(path_or_bytes, bytes):
            wav, sr = sf.read(io.BytesIO(path_or_bytes), dtype="float32", always_2d=False)
        else:
            p_str = str(path_or_bytes)
            try:
                if start_s is not None and dur_s is not None:
                    info = sf.info(p_str)
                    sf_s = max(0, int(round(start_s * info.samplerate)))
                    sf_e = min(info.frames, sf_s + int(round(dur_s * info.samplerate)))
                    wav, sr = sf.read(p_str, start=sf_s, stop=sf_e, dtype="float32", always_2d=False)
                else:
                    wav, sr = sf.read(p_str, dtype="float32", always_2d=False)
            except Exception:
                import torchaudio

                t_wav, sr = torchaudio.load(p_str)
                wav = t_wav.numpy().T.astype(np.float32)
        if wav.ndim > 1:
            if channel is not None and 0 <= channel < wav.shape[1]:
                wav = wav[:, channel]
            else:
                wav = wav.mean(axis=-1)
        if sr != target_sr:
            wav = resample_poly(wav, target_sr, sr).astype(np.float32)
        return np.ascontiguousarray(wav, dtype=np.float32)
    except Exception:
        return None


def read_jsonl_entries(manifest_path: str | Path, max_items: int = 0) -> list[dict[str, Any]]:
    p = Path(manifest_path)
    if not p.exists():
        return []
    out: list[dict[str, Any]] = []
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
                    row["audio_path"] = str(ap)
                    out.append(row)
                    if 0 < max_items <= len(out):
                        break
                elif row.get("type") in ("stereo", "dual_mono"):
                    out.append(row)
                    if 0 < max_items <= len(out):
                        break
            except Exception:
                continue
    return out


def read_jsonl_paths(manifest_path: str | Path, max_items: int = 0) -> list[str]:
    return [r["audio_path"] for r in read_jsonl_entries(manifest_path, max_items=max_items) if "audio_path" in r]


def fit_clip_length(wav: np.ndarray, target_len: int, rng: random.Random) -> np.ndarray:
    """Random-crop or zero-pad waveform to exact `target_len` samples."""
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
    """Infinite bilingual streaming dataset yielding clean, enroll, other, event, echo, real-dialogue & RIR stems."""

    def __init__(
        self,
        speech_manifest: str | Path,
        events_manifest: str | Path,
        rirs_manifest: str | Path | None = None,
        dialogues_manifest: str | Path | None = None,
        speech_tars: list[str | Path] | None = None,
        clip_sec: float = 4.8,
        sample_rate: int = 16000,
        rir_len: int = 4096,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self.speech_entries = read_jsonl_entries(speech_manifest)
        self.speech_paths = [r["audio_path"] for r in self.speech_entries]
        self.spk_to_paths: dict[str, list[str]] = {}
        for r in self.speech_entries:
            sid = r.get("spk_id")
            if sid:
                self.spk_to_paths.setdefault(str(sid), []).append(r["audio_path"])

        self.event_paths = read_jsonl_paths(events_manifest)
        self.rir_paths = read_jsonl_paths(rirs_manifest) if rirs_manifest else []
        self.dialogue_entries = read_jsonl_entries(dialogues_manifest) if dialogues_manifest else []
        self.speech_tars = [Path(p) for p in (speech_tars or []) if Path(p).exists()]
        self.clip_sec = clip_sec
        self.clip_len = int(round(clip_sec * sample_rate))
        self.sample_rate = sample_rate
        self.rir_len = rir_len
        self.seed = seed

        if not self.speech_entries and not self.speech_tars:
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
        t = np.arange(self.clip_len, dtype=np.float32) / self.sample_rate
        return (0.05 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)

    def _sample_speech_and_enroll(
        self, shard: list[dict[str, Any]], rng: random.Random
    ) -> tuple[np.ndarray, np.ndarray]:
        for _ in range(16):
            row = rng.choice(shard)
            w = load_audio_16k_mono(row["audio_path"], self.sample_rate)
            if w is None or len(w) < 4800 or float(np.sqrt(np.mean(w * w))) <= 1e-4:
                continue
            sid = row.get("spk_id")
            w_enr = None
            if sid and len(self.spk_to_paths.get(str(sid), [])) >= 2:
                cands = [p for p in self.spk_to_paths[str(sid)] if p != row["audio_path"]]
                if cands:
                    w_enr = load_audio_16k_mono(rng.choice(cands), self.sample_rate)
            if w_enr is None or len(w_enr) < 4800:
                w_enr = w  # Same-utterance fallback when speaker has 1 clip
            return fit_clip_length(w, self.clip_len, rng), fit_clip_length(w_enr, self.clip_len, rng)
        t = np.arange(self.clip_len, dtype=np.float32) / self.sample_rate
        fb = (0.05 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
        return fb, fb

    def _sample_real_dialogue(self, rng: random.Random) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Sample (user_wav, partner_wav, enroll_wav) from real dual-channel human dialogues for authentic VAP."""
        if not self.dialogue_entries:
            return None
        for _ in range(8):
            row = rng.choice(self.dialogue_entries)
            try:
                if row["type"] == "stereo":
                    info = sf.info(row["wav_path"])
                    dur_total = info.frames / max(info.samplerate, 1)
                    if dur_total < self.clip_sec + 6.0:
                        continue
                    s0 = rng.uniform(1.0, dur_total - self.clip_sec - 1.0)
                    s_enr = rng.uniform(1.0, dur_total - self.clip_sec - 1.0)
                    u_ch = rng.choice([0, 1])
                    p_ch = 1 - u_ch
                    u_w = load_audio_16k_mono(row["wav_path"], self.sample_rate, s0, self.clip_sec, channel=u_ch)
                    p_w = load_audio_16k_mono(row["wav_path"], self.sample_rate, s0, self.clip_sec, channel=p_ch)
                    e_w = load_audio_16k_mono(row["wav_path"], self.sample_rate, s_enr, self.clip_sec, channel=u_ch)
                else:
                    info0 = sf.info(row["ch0_path"])
                    info1 = sf.info(row["ch1_path"])
                    dur_total = min(info0.frames / max(info0.samplerate, 1), info1.frames / max(info1.samplerate, 1))
                    if dur_total < self.clip_sec + 6.0:
                        continue
                    s0 = rng.uniform(1.0, dur_total - self.clip_sec - 1.0)
                    s_enr = rng.uniform(1.0, dur_total - self.clip_sec - 1.0)
                    paths = [row["ch0_path"], row["ch1_path"]]
                    if rng.random() < 0.5:
                        paths = [paths[1], paths[0]]
                    u_w = load_audio_16k_mono(paths[0], self.sample_rate, s0, self.clip_sec)
                    p_w = load_audio_16k_mono(paths[1], self.sample_rate, s0, self.clip_sec)
                    e_w = load_audio_16k_mono(paths[0], self.sample_rate, s_enr, self.clip_sec)
                if u_w is None or p_w is None or e_w is None:
                    continue
                if float(np.sqrt(np.mean(u_w * u_w))) < 5e-4 and float(np.sqrt(np.mean(p_w * p_w))) < 5e-4:
                    continue
                return (
                    fit_clip_length(u_w, self.clip_len, rng),
                    fit_clip_length(p_w, self.clip_len, rng),
                    fit_clip_length(e_w, self.clip_len, rng),
                )
            except Exception:
                continue
        return None

    def _sample_rir(self, rng: random.Random) -> np.ndarray | None:
        if not self.rir_paths:
            return None
        for _ in range(8):
            w = load_audio_16k_mono(rng.choice(self.rir_paths), self.sample_rate)
            if w is not None and len(w) >= 64:
                return align_rir_direct_path(w, self.rir_len)
        return None

    def __iter__(self):
        rng, global_w, total_w = self._worker_rng()
        speech_shard = self.speech_entries[global_w::total_w] or self.speech_entries

        while True:
            u = rng.random()
            x_ev = fit_clip_length(self._sample_valid_wav(self.event_paths, rng, min_samples=1600), self.clip_len, rng)
            has_real_vap = 0.0

            if self.dialogue_entries and u < 0.25:
                # Regime 1 (25%): Real dual-channel human dialogue for authentic turn-taking VAP!
                diag = self._sample_real_dialogue(rng)
                if diag is not None:
                    x_clean, a_wav_ref, x_enroll = diag
                    x_other = np.zeros(self.clip_len, dtype=np.float32) if rng.random() < 0.5 else fit_clip_length(
                        self._sample_valid_wav(self.speech_paths, rng, 4800), self.clip_len, rng
                    )
                    has_real_vap = 1.0
                else:
                    x_clean, x_enroll = self._sample_speech_and_enroll(speech_shard, rng)
                    x_other = fit_clip_length(self._sample_valid_wav(self.speech_paths, rng, 4800), self.clip_len, rng)
                    a_wav_ref = fit_clip_length(self._sample_valid_wav(self.speech_paths, rng, 4800), self.clip_len, rng)
            elif u < 0.35:
                # Regime 2 (10%): Pure non-speech / environmental events (Track 2 zero-hallucination negative!)
                _, x_enroll = self._sample_speech_and_enroll(speech_shard, rng)
                x_clean = np.zeros(self.clip_len, dtype=np.float32)
                x_other = np.zeros(self.clip_len, dtype=np.float32)
                a_wav_ref = np.zeros(self.clip_len, dtype=np.float32)
            elif u < 0.45:
                # Regime 3 (10%): Pure-echo or bystander+echo with SILENT target (Track 3C rejection negative!)
                _, x_enroll = self._sample_speech_and_enroll(speech_shard, rng)
                x_clean = np.zeros(self.clip_len, dtype=np.float32)
                a_wav_ref = fit_clip_length(self._sample_valid_wav(self.speech_paths, rng, 4800), self.clip_len, rng)
                if rng.random() < 0.5:
                    x_other = np.zeros(self.clip_len, dtype=np.float32)
                else:
                    x_other = fit_clip_length(self._sample_valid_wav(self.speech_paths, rng, 4800), self.clip_len, rng)
            elif u < 0.55:
                # Regime 4 (10%): Clean-only target speech (preserves clean 16k/8k ASR fidelity)
                x_clean, x_enroll = self._sample_speech_and_enroll(speech_shard, rng)
                x_other = np.zeros(self.clip_len, dtype=np.float32)
                a_wav_ref = np.zeros(self.clip_len, dtype=np.float32)
                x_ev = np.zeros(self.clip_len, dtype=np.float32)
            else:
                # Regime 5 (45%): Full multi-source overlap + nonlinear echo + events
                x_clean, x_enroll = self._sample_speech_and_enroll(speech_shard, rng)
                x_other = fit_clip_length(self._sample_valid_wav(self.speech_paths, rng, 4800), self.clip_len, rng)
                if rng.random() < 0.70:
                    delay_other = rng.randint(int(0.4 * self.sample_rate), int(1.6 * self.sample_rate))
                    if delay_other < self.clip_len:
                        shifted = np.zeros_like(x_other)
                        shifted[delay_other:] = x_other[: self.clip_len - delay_other]
                        x_other = shifted
                if rng.random() < 0.75:
                    a_wav_ref = fit_clip_length(self._sample_valid_wav(self.speech_paths, rng, 4800), self.clip_len, rng)
                else:
                    a_wav_ref = np.zeros(self.clip_len, dtype=np.float32)

            item: dict[str, Any] = {
                "x_clean": torch.from_numpy(x_clean),
                "x_enroll": torch.from_numpy(x_enroll),
                "x_other": torch.from_numpy(x_other),
                "x_ev": torch.from_numpy(x_ev),
                "a_wav_ref": torch.from_numpy(a_wav_ref),
                "has_real_vap": torch.tensor(has_real_vap, dtype=torch.float32),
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
    x_enroll = torch.stack([b["x_enroll"] for b in batch], dim=0)
    x_other = torch.stack([b["x_other"] for b in batch], dim=0)
    x_ev = torch.stack([b["x_ev"] for b in batch], dim=0)
    a_wav_ref = torch.stack([b["a_wav_ref"] for b in batch], dim=0)
    has_real_vap = torch.stack([b["has_real_vap"] for b in batch], dim=0)
    rirs = None
    if all("rirs" in b for b in batch):
        r_target = torch.stack([b["rirs"][0] for b in batch], dim=0)
        r_other = torch.stack([b["rirs"][1] for b in batch], dim=0)
        r_echo = torch.stack([b["rirs"][2] for b in batch], dim=0)
        rirs = torch.cat([r_target, r_other, r_echo], dim=0)
    return {
        "x_clean": x_clean,
        "x_enroll": x_enroll,
        "x_other": x_other,
        "x_ev": x_ev,
        "a_wav_ref": a_wav_ref,
        "has_real_vap": has_real_vap,
        "rirs": rirs,
    }
