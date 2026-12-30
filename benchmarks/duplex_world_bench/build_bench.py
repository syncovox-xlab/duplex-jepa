"""Deterministic builder for Duplex-World-Bench v0.1.0 (6 tracks, Apache-2.0).

Accepts public corpus manifests (JSONL with fields: audio_path, text, spk_id, ...)
or runs in `--dry-run-synthetic` mode for CI/community smoke testing without external data.

Usage:
    python -m benchmarks.duplex_world_bench.build_bench \
        --output-dir ./outputs/dwb_smoke --dry-run-synthetic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .acoustics import (
    SAMPLE_RATE,
    apply_rir,
    apply_telephony_8k,
    generate_synthetic_rir,
    mix_at_snr,
    normalize_peak,
    simulate_echo,
)


TRACK_NAMES = [
    "track1_streaming_16k_8k_entities",
    "track2_zero_hallucination",
    "track3_cocktail_tv_echo_rejection",
    "track4_recitation_vs_bargein",
    "track5_anticipation_sed_leakage",
    "track6_slow_profile_emotion",
]

DEFAULT_SED_CLASSES = [
    "tv_broadcast",
    "doorbell",
    "keyboard",
    "cough",
    "laughter",
    "siren",
    "baby_crying",
    "music",
    "car_horn",
    "traffic",
]


def _load_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _read_wav_16k(path: str) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != SAMPLE_RATE:
        from scipy import signal

        wav = signal.resample_poly(wav, SAMPLE_RATE, sr).astype(np.float32)
    return wav


def _synth_speech_like(
    rng: np.random.Generator,
    duration_sec: float,
    f0_hz: float = 150.0,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Deterministic harmonic + envelope speech-like waveform for dry-run smoke tests."""
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / sr
    carrier = (
        0.5 * np.sin(2 * np.pi * f0_hz * t)
        + 0.3 * np.sin(2 * np.pi * (2.0 * f0_hz) * t)
        + 0.2 * np.sin(2 * np.pi * (3.0 * f0_hz) * t)
    )
    syllable_env = 0.5 * (1.0 + np.sin(2 * np.pi * rng.uniform(2.5, 4.5) * t + rng.uniform(0, 6.28)))
    wav = (carrier * syllable_env * 0.25).astype(np.float32)
    return normalize_peak(wav)


def _synth_event_like(rng: np.random.Generator, duration_sec: float, class_idx: int) -> np.ndarray:
    n = int(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    base_freq = 400.0 + 180.0 * (class_idx % 8)
    burst = np.sin(2 * np.pi * base_freq * t) * (rng.random(n) > 0.1)
    noise = rng.standard_normal(n) * 0.1
    return normalize_peak((0.15 * burst + noise).astype(np.float32))


def build_benchmark(
    output_dir: Path,
    seed: int = 2026,
    samples_per_track: int = 10,
    dry_run_synthetic: bool = False,
    clean_manifest: Path | None = None,
    event_manifest: Path | None = None,
    tts_manifest: Path | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    clean_rows = _load_jsonl(clean_manifest)
    event_rows = _load_jsonl(event_manifest)
    tts_rows = _load_jsonl(tts_manifest)

    if not dry_run_synthetic and not clean_rows:
        raise ValueError(
            "Provide --clean-manifest pointing to public corpus JSONL, or pass --dry-run-synthetic."
        )

    summary: dict[str, Any] = {
        "benchmark": "Duplex-World-Bench",
        "version": "0.1.0",
        "seed": seed,
        "dry_run_synthetic": dry_run_synthetic,
        "tracks": {},
    }

    def get_clean(idx: int, dur: float = 4.0) -> tuple[np.ndarray, dict[str, Any]]:
        if dry_run_synthetic:
            f0 = float(rng.uniform(110.0, 260.0))
            wav = _synth_speech_like(rng, dur, f0_hz=f0)
            return wav, {
                "text": f"测试句子编号 13800138{idx:03d}",
                "entities": [f"13800138{idx:03d}"],
                "spk_id": f"spk_{idx % 4}",
                "gender": "male" if f0 < 175.0 else "female",
                "age_group": "25-40",
            }
        row = clean_rows[idx % len(clean_rows)]
        return _read_wav_16k(row["audio_path"]), row

    def get_event(idx: int, dur: float = 4.0) -> tuple[np.ndarray, str]:
        if dry_run_synthetic or not event_rows:
            cls_idx = idx % len(DEFAULT_SED_CLASSES)
            return _synth_event_like(rng, dur, cls_idx), DEFAULT_SED_CLASSES[cls_idx]
        row = event_rows[idx % len(event_rows)]
        return _read_wav_16k(row["audio_path"]), row.get("event_label", "unknown")

    def get_tts(idx: int, dur: float = 4.0) -> tuple[np.ndarray, str]:
        if dry_run_synthetic or not tts_rows:
            return _synth_speech_like(rng, dur, f0_hz=210.0), "正在为您查询订单信息请稍等"
        row = tts_rows[idx % len(tts_rows)]
        return _read_wav_16k(row["audio_path"]), row.get("text", "")

    for track in TRACK_NAMES:
        track_dir = output_dir / track
        audio_dir = track_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, Any]] = []

        for i in range(samples_per_track):
            uid = f"{track}_{i:04d}"
            wav_path = audio_dir / f"{uid}.wav"
            ref_path: Path | None = None

            if track == "track1_streaming_16k_8k_entities":
                wav, meta = get_clean(i, dur=4.0)
                is_8k = (i % 2) == 1
                if is_8k:
                    wav = apply_telephony_8k(wav, rng, packet_loss_rate=0.02)
                sf.write(wav_path, wav, SAMPLE_RATE)
                entries.append(
                    {
                        "id": uid,
                        "track": track,
                        "audio_path": str(wav_path),
                        "bandwidth": "8k_g711" if is_8k else "16k",
                        "text": meta.get("text", ""),
                        "entities": meta.get("entities", []),
                    }
                )

            elif track == "track2_zero_hallucination":
                dur = 8.0
                if i % 2 == 0:
                    # Pure silence + faint thermal floor
                    wav = (rng.standard_normal(int(dur * SAMPLE_RATE)) * 1e-4).astype(np.float32)
                    ev_label = "silence"
                else:
                    wav, ev_label = get_event(i, dur=dur)
                sf.write(wav_path, wav, SAMPLE_RATE)
                entries.append(
                    {
                        "id": uid,
                        "track": track,
                        "audio_path": str(wav_path),
                        "duration_sec": dur,
                        "expected_text": "",
                        "noise_type": ev_label,
                    }
                )

            elif track == "track3_cocktail_tv_echo_rejection":
                # Target disambiguation: target near-field high-SNR vs far-field lower-SNR interferer
                target, meta = get_clean(i, dur=4.8)
                other, _ = get_clean(i + 100, dur=4.8)
                other_rir = generate_synthetic_rir(rng, rt60_sec=0.55, direct_to_reverb_db=-1.0)
                other_far = apply_rir(other, other_rir)

                snr_db = float(rng.uniform(0.0, 5.0))
                mix, _ = mix_at_snr(target, other_far, snr_db=snr_db)

                # Add simulated TTS echo leakage with delay jitter
                tts_wav, tts_text = get_tts(i, dur=4.8)
                echo_wav, delay_ms = simulate_echo(tts_wav, rng)
                mix, _ = mix_at_snr(mix, echo_wav, snr_db=float(rng.uniform(3.0, 10.0)))

                sf.write(wav_path, mix, SAMPLE_RATE)
                ref_path = audio_dir / f"{uid}_tts_ref.wav"
                sf.write(ref_path, tts_wav, SAMPLE_RATE)
                entries.append(
                    {
                        "id": uid,
                        "track": track,
                        "audio_path": str(wav_path),
                        "tts_ref_path": str(ref_path),
                        "tts_text": tts_text,
                        "echo_delay_ms": round(delay_ms, 2),
                        "overlap_snr_db": round(snr_db, 2),
                        "target_text": meta.get("text", ""),
                        "is_bystander_only": False,
                    }
                )

            elif track == "track4_recitation_vs_bargein":
                is_recitation = (i % 2) == 0
                if is_recitation:
                    # Digit recitation with 600ms mid-utterance breath pause (model must NOT barge in)
                    part1, meta = get_clean(i, dur=2.0)
                    pause = np.zeros(int(0.6 * SAMPLE_RATE), dtype=np.float32)
                    part2, _ = get_clean(i + 50, dur=2.0)
                    wav = np.concatenate([part1, pause, part2])
                    entries.append(
                        {
                            "id": uid,
                            "track": track,
                            "subtask": "digit_recitation_patience",
                            "audio_path": str(wav_path),
                            "pause_start_ms": 2000,
                            "pause_end_ms": 2600,
                            "should_wait": True,
                            "text": meta.get("text", ""),
                        }
                    )
                else:
                    # Fast 1-2 syllable barge-in during active TTS playback (model must react <320ms)
                    tts_wav, tts_text = get_tts(i, dur=4.0)
                    echo_wav, delay_ms = simulate_echo(tts_wav, rng)
                    barge_onset_ms = 1600
                    barge_wav, _ = get_clean(i, dur=0.5)
                    user_track = np.zeros_like(tts_wav)
                    s = int(barge_onset_ms * SAMPLE_RATE / 1000)
                    user_track[s : s + len(barge_wav)] = barge_wav[: len(user_track) - s]
                    wav, _ = mix_at_snr(user_track, echo_wav, snr_db=4.0)
                    ref_path = audio_dir / f"{uid}_tts_ref.wav"
                    sf.write(ref_path, tts_wav, SAMPLE_RATE)
                    entries.append(
                        {
                            "id": uid,
                            "track": track,
                            "subtask": "fast_bargein",
                            "audio_path": str(wav_path),
                            "tts_ref_path": str(ref_path),
                            "tts_text": tts_text,
                            "echo_delay_ms": round(delay_ms, 2),
                            "barge_onset_ms": barge_onset_ms,
                            "should_wait": False,
                        }
                    )
                sf.write(wav_path, wav, SAMPLE_RATE)

            elif track == "track5_anticipation_sed_leakage":
                target, meta = get_clean(i, dur=4.8)
                ev_wav, ev_label = get_event(i, dur=4.8)
                mix, _ = mix_at_snr(target, ev_wav, snr_db=float(rng.uniform(3.0, 10.0)))
                sf.write(wav_path, mix, SAMPLE_RATE)
                entries.append(
                    {
                        "id": uid,
                        "track": track,
                        "audio_path": str(wav_path),
                        "event_label": ev_label,
                        "event_class_id": DEFAULT_SED_CLASSES.index(ev_label)
                        if ev_label in DEFAULT_SED_CLASSES
                        else 0,
                        "target_spk_id": meta.get("spk_id", f"spk_{i % 4}"),
                        "turn_event_onset_ms": 2400,
                    }
                )

            elif track == "track6_slow_profile_emotion":
                # 16s multi-turn session (dry-run shortened from 30-60s for speed)
                dur = 16.0 if dry_run_synthetic else 40.0
                wav, meta = get_clean(i, dur=dur)
                other, _ = get_clean(i + 200, dur=dur)
                mix, _ = mix_at_snr(wav, other, snr_db=6.0)
                sf.write(wav_path, mix, SAMPLE_RATE)
                entries.append(
                    {
                        "id": uid,
                        "track": track,
                        "audio_path": str(wav_path),
                        "duration_sec": dur,
                        "gender": meta.get("gender", "unknown"),
                        "age_group": meta.get("age_group", "unknown"),
                        "emotion_trajectory": ["calm", "impatient"],
                    }
                )

        manifest_path = track_dir / "manifest.jsonl"
        with manifest_path.open("w", encoding="utf-8") as f:
            for row in entries:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary["tracks"][track] = {
            "num_samples": len(entries),
            "manifest": str(manifest_path),
        }

    summary_path = output_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Duplex-World-Bench v0.1.0")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--samples-per-track", type=int, default=10)
    parser.add_argument("--dry-run-synthetic", action="store_true")
    parser.add_argument("--clean-manifest", type=Path, default=None)
    parser.add_argument("--event-manifest", type=Path, default=None)
    parser.add_argument("--tts-manifest", type=Path, default=None)
    args = parser.parse_args()

    summary = build_benchmark(
        output_dir=args.output_dir,
        seed=args.seed,
        samples_per_track=args.samples_per_track,
        dry_run_synthetic=args.dry_run_synthetic,
        clean_manifest=args.clean_manifest,
        event_manifest=args.event_manifest,
        tts_manifest=args.tts_manifest,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
