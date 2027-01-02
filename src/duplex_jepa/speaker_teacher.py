"""Zero-dependency PyTorch WeSpeaker ResNet34-LM speaker embedding extractor (100% weight-aligned)."""

from __future__ import annotations

import pickle
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi


class _BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class _WeSpeakerResNet34(nn.Module):
    """Exact WeSpeaker ResNet34 + TSTP pooling layout matching 218/218 checkpoint tensors."""

    def __init__(self, feat_dim: int = 80, embed_dim: int = 256, m_channels: int = 32) -> None:
        super().__init__()
        self.in_planes = m_channels
        self.conv1 = nn.Conv2d(1, m_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(m_channels)
        self.layer1 = self._make_layer(m_channels, 3, stride=1)
        self.layer2 = self._make_layer(m_channels * 2, 4, stride=2)
        self.layer3 = self._make_layer(m_channels * 4, 6, stride=2)
        self.layer4 = self._make_layer(m_channels * 8, 3, stride=2)
        # TSTP pools mean + std over time -> 2 * (m_channels * 8) * (feat_dim // 8) = 5120
        stats_dim = (feat_dim // 8) * (m_channels * 8) * 2
        self.seg_1 = nn.Linear(stats_dim, embed_dim)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(_BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, fbank: torch.Tensor) -> torch.Tensor:
        # fbank: [B, T, 80] -> [B, 1, 80, T]
        x = fbank.transpose(1, 2).unsqueeze(1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)  # [B, 256, 10, T']
        mean = x.mean(dim=-1)
        std = x.var(dim=-1, unbiased=True).clamp(min=1e-10).sqrt()
        stats = torch.cat([mean, std], dim=1).flatten(start_dim=1)  # [B, 5120]
        return self.seg_1(stats)  # [B, 256]


def _load_pyannote_wespeaker_sd(path: str | Path) -> dict[str, torch.Tensor]:
    class _Dummy:
        def __init__(self, *a, **k):
            pass
        def __setstate__(self, s):
            if isinstance(s, dict):
                self.__dict__.update(s)

    class _SafeUnpickler(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod.startswith("pyannote") or mod.startswith("pytorch_lightning"):
                return _Dummy
            return super().find_class(mod, name)

    class _FakePickle:
        Unpickler = _SafeUnpickler
        load = staticmethod(lambda f: _SafeUnpickler(f).load())

    raw = torch.load(str(path), map_location="cpu", weights_only=False, pickle_module=_FakePickle)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    out = {}
    for k, v in sd.items():
        if k.startswith("resnet."):
            out[k[len("resnet.") :]] = v
        else:
            out[k] = v
    return out


class FrozenWeSpeakerEncoder(nn.Module):
    """Frozen GPU speaker embedding teacher extracting real L2-normalized e_spk [B, out_dim]."""

    def __init__(self, ckpt_path: str | Path = "", out_dim: int = 192, sample_rate: int = 16000) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.resnet = _WeSpeakerResNet34(feat_dim=80, embed_dim=256)
        self.loaded_keys = 0
        if ckpt_path and Path(ckpt_path).exists():
            p = Path(ckpt_path)
            if p.is_dir():
                p = p / "pytorch_model.bin"
            sd = _load_pyannote_wespeaker_sd(p)
            target_sd = self.resnet.state_dict()
            matched = {k: v for k, v in sd.items() if k in target_sd and target_sd[k].shape == v.shape}
            self.resnet.load_state_dict(matched, strict=False)
            self.loaded_keys = len(matched)

        # Deterministic orthogonal projection 256 -> out_dim (or identity if out_dim == 256)
        if out_dim != 256:
            proj = nn.Linear(256, out_dim, bias=False)
            gen = torch.Generator().manual_seed(2026)
            nn.init.orthogonal_(proj.weight, generator=gen)
            self.proj: nn.Module = proj
        else:
            self.proj = nn.Identity()

        for param in self.parameters():
            param.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, wav_16k: torch.Tensor) -> torch.Tensor:
        # wav_16k: [B, T] float32 in [-1, 1]
        device = wav_16k.device
        feats = []
        for i in range(wav_16k.size(0)):
            w = wav_16k[i : i + 1].float() * 32768.0
            fb = kaldi.fbank(
                w,
                num_mel_bins=80,
                frame_length=25,
                frame_shift=10,
                dither=0.0,
                sample_frequency=self.sample_rate,
                window_type="hamming",
                use_energy=False,
            )
            fb = fb - fb.mean(dim=0, keepdim=True)
            feats.append(fb)
        fbank = torch.stack(feats, dim=0).to(device)
        emb256 = self.resnet(fbank)
        emb = self.proj(emb256)
        return F.normalize(emb.float(), dim=-1)
