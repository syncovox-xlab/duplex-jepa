"""GPU-accelerated batch physical-acoustics online mixer + exact causal 128-Mel frontend.

Matches the exact causal STFT & Slaney 128-Mel filterbank specification (n_fft=400, hop=160,
log10 dynamic-range floor [-7.0, +3.0], (x + 4)/4 normalization) required by the 300M
pretrained audio encoder, with zero future lookahead.
"""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_slaney_mel_filters(sr: int = 16000, n_fft: int = 400, n_mels: int = 128) -> torch.Tensor:
    """Return exact Whisper/librosa Slaney-normalized Mel filterbank [n_mels, n_fft // 2 + 1]."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(f: np.ndarray | float) -> np.ndarray:
        arr = np.asarray(f, dtype=np.float64)
        m = (arr - f_min) / f_sp
        mask = arr >= min_log_hz
        return np.where(mask, min_log_mel + np.log(np.maximum(arr, 1e-10) / min_log_hz) / logstep, m)

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        arr = np.asarray(m, dtype=np.float64)
        f = f_min + f_sp * arr
        mask = arr >= min_log_mel
        return np.where(mask, min_log_hz * np.exp(logstep * (arr - min_log_mel)), f)

    mels = np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2.0), n_mels + 2)
    mel_f = mel_to_hz(mels)
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fft_freqs)

    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, np.newaxis]
    return torch.from_numpy(weights.astype(np.float32))


def gpu_fft_convolve(wav: torch.Tensor, rir: torch.Tensor) -> torch.Tensor:
    """Batched GPU FFT convolution aligned to sample 0 (direct-path peak)."""
    _, t = wav.shape
    l = rir.size(1)
    n_fft = 1 << (t + l - 1).bit_length()
    w_f = torch.fft.rfft(wav.float(), n=n_fft, dim=-1)
    r_f = torch.fft.rfft(rir.float(), n=n_fft, dim=-1)
    full = torch.fft.irfft(w_f * r_f, n=n_fft, dim=-1)
    return full[:, :t].to(wav.dtype)


def synth_batch_rir(
    batch_size: int,
    length: int = 4096,
    rt60_range: tuple[float, float] = (0.15, 0.55),
    direct_to_reverb_db: float = 4.0,
    sr: int = 16000,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Generate a batch of exponential-decay synthetic RIRs directly on GPU."""
    t = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(0) / sr
    rt60 = torch.empty(batch_size, 1, device=device).uniform_(*rt60_range)
    decay = torch.exp(-6.907755 * t / rt60.clamp(min=0.05))
    tail = torch.randn(batch_size, length, device=device) * decay
    tail[:, 0] = 0.0
    tail_rms = tail.pow(2).mean(dim=-1, keepdim=True).add(1e-8).sqrt()
    direct = tail_rms * (10.0 ** (direct_to_reverb_db / 20.0))
    rir = tail.clone()
    rir[:, 0:1] = direct.clamp(min=1e-3)
    return rir / rir.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def scale_to_snr(target: torch.Tensor, interferer: torch.Tensor, snr_db: torch.Tensor) -> torch.Tensor:
    """Scale interferer [B, T] to achieve per-sample SNR (dB) [B, 1] relative to target [B, T].
    When target is silent (pure-echo / non-speech negative sample), uses an independent 0.10 reference RMS.
    """
    t_rms = target.pow(2).mean(dim=-1, keepdim=True).add(1e-10).sqrt()
    i_rms = interferer.pow(2).mean(dim=-1, keepdim=True).add(1e-10).sqrt()
    ref_rms = torch.where(t_rms > 1e-3, t_rms, torch.full_like(t_rms, 0.10))
    desired = ref_rms / (10.0 ** (snr_db / 20.0))
    # Preserve zero interferers as exact zeros
    gain = torch.where(i_rms > 1e-5, desired / i_rms, torch.zeros_like(i_rms))
    return interferer * gain


def gpu_telephony_8k_g711_plc(
    wav: torch.Tensor,
    prob: float = 0.25,
    plc_rate: float = 0.02,
    mu: int = 255,
) -> torch.Tensor:
    """Apply GPU-accelerated 8 kHz G.711 mu-law + 2% PLC telephony degradation to a random subset of the batch."""
    b, t = wav.shape
    if prob <= 0.0 or b == 0:
        return wav
    apply_mask = torch.rand(b, device=wav.device) < prob
    if not apply_mask.any():
        return wav
    out = wav.clone()
    sub = out[apply_mask]  # [Bs, T]
    # 16k -> 8k anti-aliased downsample + 8k -> 16k linear upsample
    sub_8k = F.avg_pool1d(sub.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)
    # 8-bit G.711 mu-law companding quantization
    xc = sub_8k.clamp(-1.0, 1.0)
    enc = torch.sign(xc) * torch.log1p(mu * xc.abs()) / math.log1p(mu)
    q = torch.round((enc + 1.0) * 127.5) / 127.5 - 1.0
    dec = torch.sign(q) * (1.0 / mu) * ((1.0 + mu) ** q.abs() - 1.0)
    # 20ms frame packet loss concealment (160 samples @ 8 kHz)
    frame_8k = 160
    n_f = dec.size(1) // frame_8k
    if n_f > 1 and plc_rate > 0.0:
        dec_f = dec[:, : n_f * frame_8k].view(dec.size(0), n_f, frame_8k)
        drop = (torch.rand(dec.size(0), n_f, 1, device=wav.device) < plc_rate)
        # Simple PLC: attenuate dropped packets by 0.15x (or zero)
        dec_f = torch.where(drop, dec_f * 0.15, dec_f)
        dec = torch.cat([dec_f.reshape(dec.size(0), -1), dec[:, n_f * frame_8k :]], dim=-1)
    up = F.interpolate(dec.unsqueeze(1), size=t, mode="linear", align_corners=False).squeeze(1)
    out[apply_mask] = up.to(wav.dtype)
    return out


class CausalWhisperMelFrontend(nn.Module):
    """Strictly causal 10ms Slaney 128-bin Log10-Mel extractor (n_fft=400, hop=160).

    Produces identical frames whether invoked offline on a full waveform or chunk-by-chunk
    with `wav_tail` (last 240 samples).
    """

    N_FFT = 400
    HOP_LENGTH = 160
    REF_MAX = 1.0

    def __init__(self, sr: int = 16000, n_mels: int = 128) -> None:
        super().__init__()
        self.sr = sr
        self.n_mels = n_mels
        self.register_buffer("window", torch.hann_window(self.N_FFT, dtype=torch.float32))
        self.register_buffer("mel_fb", build_slaney_mel_filters(sr, self.N_FFT, n_mels))

    def forward(
        self,
        wav: torch.Tensor,
        wav_tail: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert 16kHz waveform [B, N] -> causal Log10-Mel [B, T_10, 128] + next wav_tail [B, 240].

        Note: Drops the final extra frame at N // 160 when N is a multiple of 160 so 2560 samples
        (160ms) yields exactly 16 Mel frames (10ms each) with zero boundary drift across chunks.
        """
        pad_len = self.N_FFT - self.HOP_LENGTH  # 240 samples
        wav_f = wav.float()
        if wav_tail is None:
            wav_pad = F.pad(wav_f, (pad_len, 0))
        else:
            wav_pad = torch.cat([wav_tail.float(), wav_f], dim=-1)

        # Keep exact multiple of HOP_LENGTH frames: N samples -> N // 160 frames
        n_frames = wav_f.size(-1) // self.HOP_LENGTH
        needed_samples = pad_len + (n_frames - 1) * self.HOP_LENGTH + self.N_FFT if n_frames > 0 else 0
        next_tail = wav_pad[:, -pad_len:].detach()
        if n_frames == 0:
            return wav_f.new_zeros((wav_f.size(0), 0, self.n_mels)), next_tail

        stft = torch.stft(
            wav_pad[:, :needed_samples],
            n_fft=self.N_FFT,
            hop_length=self.HOP_LENGTH,
            win_length=self.N_FFT,
            window=self.window,
            center=False,
            return_complex=True,
        )
        power = stft.abs().pow(2.0)  # [B, 201, T_10]
        mel = torch.matmul(self.mel_fb, power)  # [B, 128, T_10]
        log_spec = mel.clamp(min=1e-10).log10()
        log_spec = log_spec.clamp(min=self.REF_MAX - 8.0, max=self.REF_MAX + 2.0)
        log_spec = (log_spec + 4.0) / 4.0
        return log_spec.transpose(1, 2).contiguous(), next_tail


class GPUOnlineAcousticMixer(nn.Module):
    """Pure-GPU batched online mixer returning x_mic, clean stems, a_wav, and dual-channel VAD."""

    def __init__(
        self,
        sr: int = 16000,
        n_mels: int = 128,
        other_snr_range: tuple[float, float] = (0.0, 6.0),
        event_snr_range: tuple[float, float] = (3.0, 12.0),
        echo_snr_range: tuple[float, float] = (-5.0, 8.0),
        telephony_prob: float = 0.25,
    ) -> None:
        super().__init__()
        self.sr = sr
        self.n_mels = n_mels
        self.other_snr_range = other_snr_range
        self.event_snr_range = event_snr_range
        self.echo_snr_range = echo_snr_range
        self.telephony_prob = telephony_prob
        self.mel_frontend = CausalWhisperMelFrontend(sr=sr, n_mels=n_mels)

    def wav_to_causal_mel(self, wav: torch.Tensor) -> torch.Tensor:
        mel, _ = self.mel_frontend(wav)
        return mel

    @torch.no_grad()
    def forward(
        self,
        x_clean: torch.Tensor,
        x_other: torch.Tensor,
        x_ev: torch.Tensor,
        a_wav_ref: torch.Tensor,
        external_rirs: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Mix stems on GPU and extract strictly causal 10ms Log10-Mel features."""
        b, t = x_clean.shape
        device = x_clean.device

        if external_rirs is not None and external_rirs.size(0) >= 3 * b:
            rir_target = external_rirs[:b]
            rir_other = external_rirs[b : 2 * b]
            rir_echo = external_rirs[2 * b : 3 * b]
        else:
            rir_target = synth_batch_rir(b, direct_to_reverb_db=8.0, device=device)
            rir_other = synth_batch_rir(b, direct_to_reverb_db=-1.0, device=device)
            rir_echo = synth_batch_rir(b, direct_to_reverb_db=2.0, device=device)

        t_rev = gpu_fft_convolve(x_clean, rir_target)
        o_rev = gpu_fft_convolve(x_other, rir_other)

        drive = 1.8
        echo_nl = torch.tanh(drive * a_wav_ref) / math.tanh(drive)
        echo_rev = gpu_fft_convolve(echo_nl, rir_echo)
        echo_delayed = torch.zeros_like(echo_rev)
        delays = torch.randint(160, 2400, (b,), device=device)
        for i in range(b):
            d = int(delays[i].item())
            if d < t:
                echo_delayed[i, d:] = echo_rev[i, : t - d]

        snr_o = torch.empty(b, 1, device=device).uniform_(*self.other_snr_range)
        snr_e = torch.empty(b, 1, device=device).uniform_(*self.event_snr_range)
        snr_a = torch.empty(b, 1, device=device).uniform_(*self.echo_snr_range)

        o_scaled = scale_to_snr(t_rev, o_rev, snr_o)
        e_scaled = scale_to_snr(t_rev, x_ev, snr_e)
        a_scaled = scale_to_snr(t_rev, echo_delayed, snr_a)

        x_mic = t_rev + o_scaled + e_scaled + a_scaled
        peak = x_mic.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
        x_mic = 0.95 * x_mic / peak
        x_mic = gpu_telephony_8k_g711_plc(x_mic, prob=self.telephony_prob)

        hop_80 = 1280
        n_80 = t // hop_80
        user_vad = (
            x_clean[:, : n_80 * hop_80].view(b, n_80, hop_80).pow(2).mean(dim=-1).sqrt() > 0.015
        ).long()
        ai_vad = (
            a_wav_ref[:, : n_80 * hop_80].view(b, n_80, hop_80).pow(2).mean(dim=-1).sqrt() > 0.015
        ).long()

        # 10ms target frame log-energy for fast-branch transient supervision
        hop_10 = 160
        n_10 = t // hop_10
        target_energy_10ms = (
            x_clean[:, : n_10 * hop_10]
            .view(b, n_10, hop_10)
            .pow(2)
            .mean(dim=-1)
            .clamp(min=1e-8)
            .log10()
        )

        cursor = torch.linspace(0.0, 1.0, n_80, device=device).view(1, n_80, 1).expand(b, -1, -1)
        a_sem_vec = torch.cat(
            [
                ai_vad.float().unsqueeze(-1),
                cursor * ai_vad.float().unsqueeze(-1),
                (1.0 - cursor) * ai_vad.float().unsqueeze(-1),
                torch.zeros_like(cursor),
            ],
            dim=-1,
        )

        return {
            "mel_mic": self.wav_to_causal_mel(x_mic),
            "mel_clean": self.wav_to_causal_mel(x_clean),
            "mel_other": self.wav_to_causal_mel(x_other),
            "mel_ev": self.wav_to_causal_mel(x_ev),
            "mel_tts_ref": self.wav_to_causal_mel(a_wav_ref),
            "a_sem_vec": a_sem_vec,
            "user_vad_80ms": user_vad,
            "ai_vad_80ms": ai_vad,
            "target_energy_10ms": target_energy_10ms,
        }
