"""GPU-accelerated batch physical-acoustics online mixer.

Eliminates CPU RIR-convolution and mixing bottlenecks by executing batched FFTConv,
loudspeaker nonlinear echo simulation, and SNR-controlled mixing directly on GPU.
Strictly enforces design specificationtarget disambiguation:
  - Target speaker: near-field, higher SNR
  - Interfering speaker (x_other): far-field RIR, lower SNR (0 to +6 dB target-over-other)
  - Echo (a_wav): random delay jitter (10-150 ms) + tanh soft-clipping + RIR
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def gpu_fft_convolve(wav: torch.Tensor, rir: torch.Tensor) -> torch.Tensor:
    """Batched GPU FFT convolution aligned to RIR direct-path peak.

    Args:
        wav: [B, T]
        rir: [B, L]
    Returns:
        convolved: [B, T]
    """
    b, t = wav.shape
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
    rir = rir / rir.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return rir


def scale_to_snr(target: torch.Tensor, interferer: torch.Tensor, snr_db: torch.Tensor) -> torch.Tensor:
    """Scale interferer [B, T] to achieve per-sample SNR (dB) [B, 1] relative to target [B, T]."""
    t_rms = target.pow(2).mean(dim=-1, keepdim=True).add(1e-8).sqrt()
    i_rms = interferer.pow(2).mean(dim=-1, keepdim=True).add(1e-8).sqrt()
    desired = t_rms / (10.0 ** (snr_db / 20.0))
    return interferer * (desired / i_rms)


class GPUOnlineAcousticMixer(nn.Module):
    """Pure-GPU batched online mixer returning x_mic, clean stems, a_wav, and dual-channel VAD."""

    def __init__(
        self,
        sr: int = 16000,
        n_mels: int = 128,
        other_snr_range: tuple[float, float] = (0.0, 6.0),
        event_snr_range: tuple[float, float] = (3.0, 12.0),
        echo_snr_range: tuple[float, float] = (2.0, 10.0),
    ) -> None:
        super().__init__()
        self.sr = sr
        self.n_mels = n_mels
        self.other_snr_range = other_snr_range
        self.event_snr_range = event_snr_range
        self.echo_snr_range = echo_snr_range

        # Strict causal 10ms Log-Mel filterbank (hop=160, win=400, center=False)
        self.n_fft = 512
        self.hop_length = 160
        self.win_length = 400
        self.register_buffer("window", torch.hann_window(self.win_length))
        self.register_buffer("mel_fb", self._build_mel_fb(sr, self.n_fft, n_mels))

    @staticmethod
    def _build_mel_fb(sr: int, n_fft: int, n_mels: int) -> torch.Tensor:
        freqs = torch.linspace(0, sr / 2, n_fft // 2 + 1)
        mel_min = 2595.0 * torch.log10(torch.tensor(1.0 + 0.0 / 700.0))
        mel_max = 2595.0 * torch.log10(torch.tensor(1.0 + (sr / 2) / 700.0))
        mels = torch.linspace(mel_min, mel_max, n_mels + 2)
        hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
        fb = torch.zeros(n_mels, n_fft // 2 + 1)
        for i in range(n_mels):
            left, center, right = hz[i], hz[i + 1], hz[i + 2]
            up = (freqs - left) / (center - left + 1e-8)
            down = (right - freqs) / (right - center + 1e-8)
            fb[i] = torch.clamp(torch.minimum(up, down), min=0.0)
        return fb

    def wav_to_causal_mel(self, wav: torch.Tensor) -> torch.Tensor:
        """Compute strictly causal (left-padded, center=False) 10ms Log-Mel [B, T_10, F]."""
        pad_left = self.win_length - self.hop_length
        wav_pad = F.pad(wav.float(), (pad_left, 0))
        stft = torch.stft(
            wav_pad,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=False,
            return_complex=True,
        )
        power = stft.abs().pow(2)  # [B, F_bins, T_10]
        mel = torch.matmul(self.mel_fb, power)  # [B, n_mels, T_10]
        return torch.log(mel.clamp(min=1e-6)).transpose(1, 2)  # [B, T_10, n_mels]

    @torch.no_grad()
    def forward(
        self,
        x_clean: torch.Tensor,
        x_other: torch.Tensor,
        x_ev: torch.Tensor,
        a_wav_ref: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Mix stems on GPU and extract strictly causal 10ms Log-Mel features."""
        b, t = x_clean.shape
        device = x_clean.device

        # Near-field RIR for target, far-field RIR for interferer
        rir_target = synth_batch_rir(b, direct_to_reverb_db=8.0, device=device)
        rir_other = synth_batch_rir(b, direct_to_reverb_db=-1.0, device=device)
        rir_echo = synth_batch_rir(b, direct_to_reverb_db=2.0, device=device)

        t_rev = gpu_fft_convolve(x_clean, rir_target)
        o_rev = gpu_fft_convolve(x_other, rir_other)

        # Simulate echo nonlinearity + random delay jitter (10-150 ms)
        drive = 1.8
        echo_nl = torch.tanh(drive * a_wav_ref) / torch.tanh(torch.tensor(drive, device=device))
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

        # Derive 80ms frame energy VAD for VAP targets (1280 samples per 80ms frame @ 16kHz)
        hop_80 = 1280
        n_80 = t // hop_80
        user_vad = (
            x_clean[:, : n_80 * hop_80].view(b, n_80, hop_80).pow(2).mean(dim=-1).sqrt() > 0.02
        ).long()
        ai_vad = (
            a_wav_ref[:, : n_80 * hop_80].view(b, n_80, hop_80).pow(2).mean(dim=-1).sqrt() > 0.02
        ).long()

        # Simple 4-dim semantic action placeholder: [pb_flag, cursor_ratio, rem_sec, is_digits]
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
        }
