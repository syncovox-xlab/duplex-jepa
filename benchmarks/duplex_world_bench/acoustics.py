"""Deterministic physical-acoustics simulation utilities for Duplex-World-Bench.

Supports:
- Synthetic or external RIR convolution (direct-path aligned)
- Loudspeaker nonlinear distortion + delay jitter (0-160 ms) echo simulation
- 8 kHz G.711 mu-law telephony codec + packet loss concealment (PLC) simulation
- SNR-controlled mixing matching target disambiguation rules (near-field high-SNR target
  vs. far-field lower-SNR interferer)
"""

from __future__ import annotations

import numpy as np
from scipy import signal


SAMPLE_RATE = 16000


def rms(x: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + eps))


def normalize_peak(x: np.ndarray, peak: float = 0.95) -> np.ndarray:
    m = float(np.max(np.abs(x))) if x.size else 0.0
    if m > peak and m > 0:
        return (x * (peak / m)).astype(np.float32)
    return x.astype(np.float32)


def generate_synthetic_rir(
    rng: np.random.Generator,
    rt60_sec: float = 0.35,
    sr: int = SAMPLE_RATE,
    direct_to_reverb_db: float = 6.0,
) -> np.ndarray:
    """Generate a reproducible exponential-decay synthetic RIR when external RIRs are absent."""
    length = max(int(rt60_sec * sr), 256)
    t = np.arange(length, dtype=np.float64) / sr
    decay = np.exp(-6.907755 * t / max(rt60_sec, 0.05))
    tail = rng.standard_normal(length) * decay
    tail[0] = 0.0
    tail_rms = rms(tail)
    direct_amp = tail_rms * (10.0 ** (direct_to_reverb_db / 20.0))
    rir = tail.copy()
    rir[0] = max(direct_amp, 1e-3)
    rir = rir / (np.sqrt(np.sum(rir**2)) + 1e-8)
    return rir.astype(np.float32)


def apply_rir(wav: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """Convolve waveform with RIR aligned to the direct-path peak."""
    if wav.size == 0:
        return wav.astype(np.float32)
    peak_idx = int(np.argmax(np.abs(rir)))
    conv = signal.fftconvolve(wav.astype(np.float64), rir.astype(np.float64), mode="full")
    out = conv[peak_idx : peak_idx + len(wav)]
    return out.astype(np.float32)


def simulate_echo(
    ref_wav: np.ndarray,
    rng: np.random.Generator,
    delay_ms: float | None = None,
    drive: float = 1.8,
    rt60_sec: float = 0.40,
    sr: int = SAMPLE_RATE,
    rir: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Simulate realistic loudspeaker echo leakage with unknown delay jitter + nonlinearity + RIR."""
    if delay_ms is None:
        delay_ms = float(rng.uniform(10.0, 150.0))
    delay_samples = int(round(delay_ms * sr / 1000.0))

    # Soft-clipping loudspeaker nonlinearity
    nonlinear = np.tanh(drive * ref_wav.astype(np.float64)) / np.tanh(drive)

    if rir is None:
        rir = generate_synthetic_rir(rng, rt60_sec=rt60_sec, sr=sr, direct_to_reverb_db=2.0)
    reverb = apply_rir(nonlinear.astype(np.float32), rir)

    out = np.zeros_like(ref_wav, dtype=np.float32)
    if delay_samples < len(ref_wav):
        out[delay_samples:] = reverb[: len(ref_wav) - delay_samples]
    return out, delay_ms


def mu_law_encode_decode(x: np.ndarray, mu: int = 255) -> np.ndarray:
    """Simulate 8-bit G.711 mu-law companding quantization."""
    x_clip = np.clip(x.astype(np.float64), -1.0, 1.0)
    encoded = np.sign(x_clip) * np.log1p(mu * np.abs(x_clip)) / np.log1p(mu)
    quantized = np.round((encoded + 1.0) * 127.5) / 127.5 - 1.0
    decoded = np.sign(quantized) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quantized) - 1.0)
    return decoded.astype(np.float32)


def apply_telephony_8k(
    wav_16k: np.ndarray,
    rng: np.random.Generator,
    packet_loss_rate: float = 0.02,
    frame_ms: int = 20,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Simulate 8 kHz G.711 telephony bandwidth, mu-law quantization, and PLC packet loss."""
    if wav_16k.size == 0:
        return wav_16k.astype(np.float32)
    wav_8k = signal.resample_poly(wav_16k.astype(np.float64), up=1, down=2)
    wav_8k = mu_law_encode_decode(wav_8k)

    # Simple packet-loss simulation (20 ms frames @ 8 kHz = 160 samples)
    frame_len = int(8000 * frame_ms / 1000)
    num_frames = len(wav_8k) // frame_len
    if packet_loss_rate > 0 and num_frames > 1:
        loss_mask = rng.random(num_frames) < packet_loss_rate
        for i in range(1, num_frames):
            if loss_mask[i]:
                s, e = i * frame_len, (i + 1) * frame_len
                # Zero-order PLC with attenuation
                wav_8k[s:e] = 0.5 * wav_8k[(i - 1) * frame_len : s]

    wav_back_16k = signal.resample_poly(wav_8k, up=2, down=1)
    if len(wav_back_16k) > len(wav_16k):
        wav_back_16k = wav_back_16k[: len(wav_16k)]
    elif len(wav_back_16k) < len(wav_16k):
        wav_back_16k = np.pad(wav_back_16k, (0, len(wav_16k) - len(wav_back_16k)))
    return wav_back_16k.astype(np.float32)


def mix_at_snr(target: np.ndarray, interferer: np.ndarray, snr_db: float) -> tuple[np.ndarray, np.ndarray]:
    """Scale interferer to achieve desired SNR (dB) relative to target and return (mix, scaled_interferer)."""
    n = max(len(target), len(interferer))
    t_pad = np.pad(target, (0, n - len(target))).astype(np.float32)
    i_pad = np.pad(interferer, (0, n - len(interferer))).astype(np.float32)

    t_rms = rms(t_pad)
    i_rms = rms(i_pad)
    if i_rms < 1e-7 or t_rms < 1e-7:
        return normalize_peak(t_pad + i_pad), i_pad
    desired_i_rms = t_rms / (10.0 ** (snr_db / 20.0))
    scaled_i = i_pad * (desired_i_rms / i_rms)
    return normalize_peak(t_pad + scaled_i), scaled_i.astype(np.float32)
