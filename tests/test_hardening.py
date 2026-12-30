"""4-part acceptance test suite for Duplex-JEPA v0.1.0 architecture hardening:
  1. 397/397 pretrained audio_tower weight loading compatibility
  2. Strict causality (0.00e+00 future leakage across all outputs including spk_emb)
  3. Batch forward() vs 160ms chunk stream_step() equivalence (< 1e-5, even with active gates)
  4. Multi-GPU DDP readiness (0 parameters with grad is None + step-2 gate wakeup)
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn

from duplex_jepa.config import DuplexJEPAConfig
from duplex_jepa.gpu_mixer import CausalWhisperMelFrontend, GPUOnlineAcousticMixer
from duplex_jepa.model import DuplexJEPA, EMATargetEncoder
from duplex_jepa.train import FrozenTeachers, train_step


def test_1_pretrained_weight_loading() -> None:
    ckpt_env = os.environ.get("INIT_ENCODER_CKPT", "")
    cfg_300m = DuplexJEPAConfig.from_yaml("configs/duplex_jepa_300m.yaml")
    model = DuplexJEPA(cfg_300m)
    assert len(model.audio_tower.state_dict()) == 397, (
        f"Expected 397 audio_tower tensors, got {len(model.audio_tower.state_dict())}"
    )
    if ckpt_env and Path(ckpt_env).exists():
        info = model.load_pretrained_weights(ckpt_env)
        print(f"[PASS Test 1] Loaded {info['matched']}/{info['total_tower_params']} weights from {info['source']} (missing={len(info['missing'])})")
        assert info["matched"] == 397 and len(info["missing"]) == 0, f"Incomplete match: {info}"
    else:
        print("[PASS Test 1 (structure)] Verified exact 397-tensor audio_tower layout (set INIT_ENCODER_CKPT for real file load)")


def test_2_strict_causality(device: torch.device) -> None:
    torch.manual_seed(2026)
    cfg = DuplexJEPAConfig.tiny_smoke()
    model = DuplexJEPA(cfg).to(device).eval()

    # Wake up zero-init gates so echo_xattn, spk_cond, fast_to_main, target_alpha are ALL active!
    with torch.no_grad():
        model.tri_head.target_alpha.fill_(0.5)
        model.fast_to_main.weight.normal_(0, 0.05)
        for m in model.spk_conds.values():
            m.proj.weight.normal_(0, 0.05)
        if model.echo_xattns is not None:
            for m in model.echo_xattns.values():
                m.gate.fill_(0.5)

    # 10 chunks = 160 frames @ 10ms = 20 frames @ 80ms; mutate after chunk 5 (t_10 >= 80, t_80 >= 10)
    x1 = torch.randn(2, 160, cfg.n_mels, device=device)
    x2 = x1.clone()
    x2[:, 80:, :] = torch.randn_like(x2[:, 80:, :])

    r1 = torch.randn(2, 160, cfg.n_mels, device=device)
    r2 = r1.clone()
    r2[:, 80:, :] = torch.randn_like(r2[:, 80:, :])

    s1 = torch.randn(2, 20, 4, device=device)
    s2 = s1.clone()
    s2[:, 10:, :] = torch.randn_like(s2[:, 10:, :])
    e_spk = torch.randn(2, cfg.spk_embed_dim, device=device)

    with torch.no_grad():
        o1 = model(x1, mel_tts_ref=r1, a_sem_vec=s1, e_spk=e_spk)
        o2 = model(x2, mel_tts_ref=r2, a_sem_vec=s2, e_spk=e_spk)

    for key, cut in [
        ("h_fast", 80),
        ("z_target", 10),
        ("z_events", 10),
        ("z_other", 10),
        ("spk_emb", 10),
        ("vap_logits", 10),
    ]:
        diff = float((o1[key][:, :cut] - o2[key][:, :cut]).abs().max().item())
        print(f"  [Causality] {key:12s} max_diff = {diff:.2e}")
        assert diff == 0.0, f"Future leakage detected in {key}: {diff}"
    print("[PASS Test 2] Strict 0.00e+00 causality verified across ALL active branches!")


def test_3_batch_vs_stream_equivalence(device: torch.device) -> None:
    torch.manual_seed(2027)
    # Use left_window_80ms=9 (smaller than 20 frames) to ALSO test sliding-window eviction equivalence!
    cfg = DuplexJEPAConfig.tiny_smoke()
    cfg.left_window_80ms = 9
    model = DuplexJEPA(cfg).to(device).eval()

    # Activate all zero-init gates so every stateful path (echo_xattn, fast_branch, spk_cond) is tested!
    with torch.no_grad():
        model.tri_head.target_alpha.fill_(0.4)
        model.fast_to_main.weight.normal_(0, 0.05)
        for m in model.spk_conds.values():
            m.proj.weight.normal_(0, 0.05)
        if model.echo_xattns is not None:
            for m in model.echo_xattns.values():
                m.gate.fill_(0.6)

    # First test waveform -> Mel streaming equivalence (10 x 160ms chunks = 25600 samples)
    mel_fe = CausalWhisperMelFrontend().to(device)
    wav_full = torch.randn(1, 25600, device=device) * 0.2
    mel_full, _ = mel_fe(wav_full)
    tail = None
    mel_chunks = []
    for c in range(10):
        mc, tail = mel_fe(wav_full[:, c * 2560 : (c + 1) * 2560], wav_tail=tail)
        mel_chunks.append(mc)
    mel_stream = torch.cat(mel_chunks, dim=1)
    mel_diff = float((mel_full - mel_stream).abs().max().item())
    print(f"  [Stream Eq] Mel frontend max_diff = {mel_diff:.2e}")
    assert mel_diff < 1e-5, f"Mel streaming mismatch: {mel_diff}"

    # Now test full DuplexJEPA batch forward() vs 160ms chunk stream_step()
    ref_full = torch.randn(1, 160, cfg.n_mels, device=device)
    sem_full = torch.randn(1, 20, 4, device=device)
    e_spk = torch.randn(1, cfg.spk_embed_dim, device=device)

    with torch.no_grad():
        batch_out = model(mel_full, mel_tts_ref=ref_full, a_sem_vec=sem_full, e_spk=e_spk)

        state = None
        s_zt, s_ze, s_zo, s_spk, s_vap, s_hf, s_slow = [], [], [], [], [], [], []
        for c in range(10):
            so = model.stream_step(
                mel_chunk_10ms=mel_full[:, c * 16 : (c + 1) * 16, :],
                mel_tts_chunk_10ms=ref_full[:, c * 16 : (c + 1) * 16, :],
                a_sem_chunk=sem_full[:, c * 2 : (c + 1) * 2, :],
                e_spk=e_spk,
                state=state,
            )
            state = so["stream_state"]
            s_hf.append(so["h_fast"])
            s_zt.append(so["z_target"])
            s_ze.append(so["z_events"])
            s_zo.append(so["z_other"])
            s_spk.append(so["spk_emb"])
            s_vap.append(so["vap_logits"])
            if so["z_slow"] is not None and so["z_slow"].size(1) > 0:
                s_slow.append(so["z_slow"])

    checks = [
        ("h_fast", batch_out["h_fast"], torch.cat(s_hf, dim=1)),
        ("z_target", batch_out["z_target"], torch.cat(s_zt, dim=1)),
        ("z_events", batch_out["z_events"], torch.cat(s_ze, dim=1)),
        ("z_other", batch_out["z_other"], torch.cat(s_zo, dim=1)),
        ("spk_emb", batch_out["spk_emb"], torch.cat(s_spk, dim=1)),
        ("vap_logits", batch_out["vap_logits"], torch.cat(s_vap, dim=1)),
        ("z_slow", batch_out["z_slow"], torch.cat(s_slow, dim=1)),
    ]
    for name, b_t, s_t in checks:
        diff = float((b_t - s_t).abs().max().item())
        print(f"  [Stream Eq] {name:12s} max_diff = {diff:.2e}")
        assert diff < 1e-5, f"Batch vs stream_step mismatch on {name}: {diff}"
    print("[PASS Test 3] Batch vs stream_step equivalence < 1e-5 across ALL 7 outputs!")


def test_4_ddp_all_params_grad_and_wakeup(device: torch.device) -> None:
    torch.manual_seed(2028)
    cfg = DuplexJEPAConfig.tiny_smoke()
    model = DuplexJEPA(cfg).to(device).train()
    ema = EMATargetEncoder(model).to(device)
    teachers = FrozenTeachers(cfg).to(device)
    mixer = GPUOnlineAcousticMixer(sr=cfg.sample_rate, n_mels=cfg.n_mels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    wavs = tuple(torch.randn(4, int(3.2 * 16000), device=device) * 0.15 for _ in range(4))

    # Step 1: verify ZERO parameters have grad is None (mandatory for multi-GPU DDP!)
    opt.zero_grad(set_to_none=True)
    loss1, _ = train_step(model, model, ema, teachers, mixer, cfg, wavs, use_amp=(device.type == "cuda"))
    loss1.backward()
    none_grads = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    print(f"  [DDP Step 1] Params with grad is None: {len(none_grads)}")
    assert len(none_grads) == 0, f"DDP crash risk! Params with None grad: {none_grads}"
    opt.step()

    # Step 2: after Zero-Init gates update on Step 1, verify gated sub-branches now have non-zero grads!
    opt.zero_grad(set_to_none=True)
    loss2, _ = train_step(model, model, ema, teachers, mixer, cfg, wavs, use_amp=(device.type == "cuda"))
    loss2.backward()
    none_grads_2 = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    zero_grads_2 = [n for n, p in model.named_parameters() if p.requires_grad and p.grad.abs().sum().item() == 0.0]
    print(f"  [DDP Step 2] Params with grad is None: {len(none_grads_2)}, exact-zero grad after wakeup: {len(zero_grads_2)}")
    assert len(none_grads_2) == 0
    assert len(zero_grads_2) == 0, f"Deadlocked zero-grad params after step 2: {zero_grads_2}"
    print("[PASS Test 4] 100% of trainable parameters receive valid non-None, non-deadlocked gradients!")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Duplex-JEPA Hardening Suite on device={device}...")
    test_1_pretrained_weight_loading()
    test_2_strict_causality(device)
    test_3_batch_vs_stream_equivalence(device)
    test_4_ddp_all_params_grad_and_wakeup(device)
    print("\nALL 4 HARDENING ACCEPTANCE TESTS PASSED!")


if __name__ == "__main__":
    main()
