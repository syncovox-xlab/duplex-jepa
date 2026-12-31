"""Frozen-encoder baseline evaluator for Duplex-World-Bench v0.1.0 (Tracks 1-6 + Leakage Probes).

Evaluates any DuplexJEPA checkpoint (including step-0 pretrained audio_tower baseline)
using strictly frozen encoder representations + unified lightweight linear probes.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from duplex_jepa.config import DuplexJEPAConfig
from duplex_jepa.gpu_mixer import CausalWhisperMelFrontend
from duplex_jepa.infer_stream import vap_probs_to_user_bargein
from duplex_jepa.model import DuplexJEPA

from .evaluate import compute_pareto_auc, run_leakage_probe


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _read_wav_tensor(path: str, device: torch.device) -> torch.Tensor:
    wav, _ = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    return torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).unsqueeze(0).to(device)


@torch.no_grad()
def extract_clip_features(
    model: DuplexJEPA,
    mel_fe: CausalWhisperMelFrontend,
    audio_path: str,
    device: torch.device,
    tts_ref_path: str | None = None,
) -> dict[str, torch.Tensor]:
    wav = _read_wav_tensor(audio_path, device)
    mel_mic, _ = mel_fe(wav)
    mel_ref = None
    if tts_ref_path and Path(tts_ref_path).exists():
        ref_wav = _read_wav_tensor(tts_ref_path, device)
        mel_ref, _ = mel_fe(ref_wav)

    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        out = model(mel_mic, mel_tts_ref=mel_ref, run_predictor=True)

    zt = out["z_target"].float().squeeze(0)  # [T, D_t]
    ze = out["z_events"].float().squeeze(0)  # [T, D_e]
    zo = out["z_other"].float().squeeze(0)   # [T, D_o]
    spk = out["spk_emb"].float().squeeze(0)  # [T, 192]
    vap_p = vap_probs_to_user_bargein(out["vap_logits"]).float().squeeze(0)  # [T]
    zs = out["z_slow"].float().squeeze(0) if out["z_slow"] is not None else zt.new_zeros((0, 1))

    return {
        "z_target_mean": zt.mean(dim=0).cpu(),
        "z_events_mean": ze.mean(dim=0).cpu(),
        "z_other_mean": zo.mean(dim=0).cpu(),
        "spk_last": spk[-1].cpu(),
        "vap_seq": vap_p.cpu(),
        "z_slow_seq": zs.cpu(),
        "z_target_norm": zt.norm(dim=-1).mean().cpu(),
        "z_other_norm": zo.norm(dim=-1).mean().cpu(),
    }


def eval_binary_probe_far(features: torch.Tensor, labels: torch.Tensor, target_recall: float = 0.90) -> dict[str, float]:
    """Train frozen linear binary classifier and report Val Acc + FAR at target recall."""
    torch.manual_seed(2026)
    n, d = features.shape
    perm = torch.randperm(n)
    split = int(0.75 * n)
    tx, vx = features[perm[:split]], features[perm[split:]]
    ty, vy = labels[perm[:split]].float(), labels[perm[split:]].float()

    clf = nn.Linear(d, 1)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(100):
        opt.zero_grad()
        loss = loss_fn(clf(tx).squeeze(-1), ty)
        loss.backward()
        opt.step()

    with torch.no_grad():
        probs = torch.sigmoid(clf(vx).squeeze(-1))
        acc = float(((probs >= 0.5).float() == vy).float().mean().item())
        pos_probs = probs[vy == 1.0]
        neg_probs = probs[vy == 0.0]
        if len(pos_probs) > 0 and len(neg_probs) > 0:
            thresh = float(torch.quantile(pos_probs, max(0.0, 1.0 - target_recall)).item())
            far = float((neg_probs >= thresh).float().mean().item())
        else:
            far = 1.0
    return {"val_acc": round(acc, 4), "far_at_90pct_recall": round(far, 4)}


def compute_macro_map_probe(features: torch.Tensor, labels: torch.Tensor, num_classes: int) -> dict[str, float]:
    """Train linear probe and report both Top-1 Acc and Macro-mAP (1-vs-rest AP)."""
    torch.manual_seed(2026)
    n, d = features.shape
    perm = torch.randperm(n)
    split = int(0.75 * n)
    tx, vx = features[perm[:split]], features[perm[split:]]
    ty, vy = labels[perm[:split]], labels[perm[split:]]

    clf = nn.Linear(d, num_classes)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(120):
        opt.zero_grad()
        loss = loss_fn(clf(tx), ty)
        loss.backward()
        opt.step()

    with torch.no_grad():
        logits = clf(vx)
        probs = torch.softmax(logits, dim=-1).numpy()
        y_np = vy.numpy()
        acc = float((probs.argmax(axis=-1) == y_np).mean())

        aps = []
        for c in range(num_classes):
            y_bin = (y_np == c).astype(np.float32)
            if y_bin.sum() == 0:
                continue
            order = np.argsort(-probs[:, c])
            y_sorted = y_bin[order]
            tp = np.cumsum(y_sorted)
            prec = tp / np.arange(1, len(y_sorted) + 1)
            ap = float((prec * y_sorted).sum() / y_bin.sum())
            aps.append(ap)
        macro_map = float(np.mean(aps)) if aps else 0.0
    return {"val_acc": round(acc, 4), "macro_mAP": round(macro_map, 4), "chance": round(1.0 / max(num_classes, 1), 4)}


def evaluate_all_tracks(
    bench_dir: Path,
    cfg: DuplexJEPAConfig,
    ckpt_path: str,
    device: torch.device,
) -> dict[str, Any]:
    model = DuplexJEPA(cfg).to(device).eval()
    load_info: dict[str, Any] = {"source": "random_init", "matched": 0}
    if ckpt_path and Path(ckpt_path).exists():
        load_info = model.load_pretrained_weights(ckpt_path)

    mel_fe = CausalWhisperMelFrontend(sr=cfg.sample_rate, n_mels=cfg.n_mels).to(device).eval()
    results: dict[str, Any] = {
        "bench_dir": str(bench_dir),
        "model_preset": cfg.model_preset,
        "load_info": {k: v for k, v in load_info.items() if k not in ("missing", "unexpected")},
        "tracks": {},
    }

    # --- Track 1: 16k vs 8k G.711 stability + speaker probe ---
    t1_rows = _load_jsonl(bench_dir / "track1_streaming_16k_8k_entities/manifest.jsonl")
    t1_zt, t1_spk, t1_bw, t1_spkid = [], [], [], []
    spk_map = sorted({r["spk_id"] for r in t1_rows})
    for r in t1_rows:
        f = extract_clip_features(model, mel_fe, r["audio_path"], device)
        t1_zt.append(f["z_target_mean"])
        t1_spk.append(f["spk_last"])
        t1_bw.append(1 if r["bandwidth"] == "8k_g711" else 0)
        t1_spkid.append(spk_map.index(r["spk_id"]))
    t1_zt_t = torch.stack(t1_zt)
    t1_bw_t = torch.tensor(t1_bw)
    c16 = F.normalize(t1_zt_t[t1_bw_t == 0].mean(dim=0, keepdim=True), dim=-1)
    c8 = F.normalize(t1_zt_t[t1_bw_t == 1].mean(dim=0, keepdim=True), dim=-1)
    results["tracks"]["track1"] = {
        "num_samples": len(t1_rows),
        "cos_sim_16k_vs_8k_centroid": round(float((c16 * c8).sum().item()), 4),
        "z_target_spk_probe": run_leakage_probe(t1_zt_t, torch.tensor(t1_spkid), len(spk_map)),
        "spk_emb_probe": run_leakage_probe(torch.stack(t1_spk), torch.tensor(t1_spkid), len(spk_map)),
    }

    # --- Track 2: Zero-hallucination (silence vs non-speech event separation) ---
    t2_rows = _load_jsonl(bench_dir / "track2_zero_hallucination/manifest.jsonl")
    t2_zt, t2_ze, t2_is_noise = [], [], []
    for r in t2_rows:
        f = extract_clip_features(model, mel_fe, r["audio_path"], device)
        t2_zt.append(f["z_target_mean"])
        t2_ze.append(f["z_events_mean"])
        t2_is_noise.append(0 if r["noise_type"] == "silence" else 1)
    t2_lbl = torch.tensor(t2_is_noise)
    results["tracks"]["track2"] = {
        "num_samples": len(t2_rows),
        "z_events_silence_vs_noise": eval_binary_probe_far(torch.stack(t2_ze), t2_lbl),
        "z_target_silence_vs_noise": eval_binary_probe_far(torch.stack(t2_zt), t2_lbl),
    }

    # --- Track 3: Cocktail-party + TV/Bystander + Echo Rejection ---
    t3_rows = _load_jsonl(bench_dir / "track3_cocktail_tv_echo_rejection/manifest.jsonl")
    t3_zt, t3_zo, t3_has_target = [], [], []
    for r in t3_rows:
        f = extract_clip_features(model, mel_fe, r["audio_path"], device, tts_ref_path=r.get("tts_ref_path"))
        t3_zt.append(f["z_target_mean"])
        t3_zo.append(f["z_other_mean"])
        t3_has_target.append(0 if r["is_bystander_only"] else 1)
    t3_lbl = torch.tensor(t3_has_target)
    results["tracks"]["track3"] = {
        "num_samples": len(t3_rows),
        "target_vs_bystander_z_target": eval_binary_probe_far(torch.stack(t3_zt), t3_lbl, target_recall=0.90),
        "target_vs_bystander_z_other": eval_binary_probe_far(torch.stack(t3_zo), t3_lbl, target_recall=0.90),
    }

    # --- Track 4: Recitation patience vs Fast barge-in Pareto AUC ---
    t4_rows = _load_jsonl(bench_dir / "track4_recitation_vs_bargein/manifest.jsonl")
    wait_scores, barge_scores = [], []
    for r in t4_rows:
        f = extract_clip_features(model, mel_fe, r["audio_path"], device, tts_ref_path=r.get("tts_ref_path"))
        vap_seq = f["vap_seq"]
        if r["should_wait"]:
            # Pause window 2000-2600ms -> 80ms frames 25..32
            s, e = min(25, len(vap_seq) - 1), min(33, len(vap_seq))
            wait_scores.append(float(vap_seq[s:e].max().item()))
        else:
            # Fast barge-in window 1600-1920ms -> 80ms frames 20..24
            s, e = min(20, len(vap_seq) - 1), min(25, len(vap_seq))
            barge_scores.append(float(vap_seq[s:e].max().item()))
    thresholds = np.linspace(0.0, 1.0, 21)
    patience_rates = [float(np.mean([w < th for w in wait_scores])) for th in thresholds]
    fast_barge_rates = [float(np.mean([b >= th for b in barge_scores])) for th in thresholds]
    results["tracks"]["track4"] = {
        "num_samples": len(t4_rows),
        "pareto_auc": round(compute_pareto_auc(patience_rates, fast_barge_rates), 4),
        "mean_wait_barge_score": round(float(np.mean(wait_scores)), 4),
        "mean_fast_barge_score": round(float(np.mean(barge_scores)), 4),
    }

    # --- Track 5: In-Branch SED/Speaker Utility + Cross-Branch Leakage Probes ---
    t5_rows = _load_jsonl(bench_dir / "track5_anticipation_sed_leakage/manifest.jsonl")
    t5_zt, t5_ze, t5_zo, t5_spk, t5_ev_y, t5_spk_y = [], [], [], [], [], []
    t5_spks = sorted({r["target_spk_id"] for r in t5_rows})
    num_ev_cls = max(r["event_class_id"] for r in t5_rows) + 1
    for r in t5_rows:
        f = extract_clip_features(model, mel_fe, r["audio_path"], device)
        t5_zt.append(f["z_target_mean"])
        t5_ze.append(f["z_events_mean"])
        t5_zo.append(f["z_other_mean"])
        t5_spk.append(f["spk_last"])
        t5_ev_y.append(int(r["event_class_id"]))
        t5_spk_y.append(t5_spks.index(r["target_spk_id"]))

    zt_t, ze_t, zo_t, spk_t = torch.stack(t5_zt), torch.stack(t5_ze), torch.stack(t5_zo), torch.stack(t5_spk)
    ev_y_t, spk_y_t = torch.tensor(t5_ev_y), torch.tensor(t5_spk_y)
    results["tracks"]["track5"] = {
        "num_samples": len(t5_rows),
        "num_event_classes": num_ev_cls,
        "num_speaker_classes": len(t5_spks),
        "in_branch_sed_z_events": compute_macro_map_probe(ze_t, ev_y_t, num_ev_cls),
        "in_branch_spk_z_target": run_leakage_probe(zt_t, spk_y_t, len(t5_spks)),
        "in_branch_spk_head": run_leakage_probe(spk_t, spk_y_t, len(t5_spks)),
        "leakage_z_target_to_events": run_leakage_probe(zt_t, ev_y_t, num_ev_cls),
        "leakage_z_events_to_target_spk": run_leakage_probe(ze_t, spk_y_t, len(t5_spks)),
        "leakage_z_other_to_target_spk": run_leakage_probe(zo_t, spk_y_t, len(t5_spks)),
    }

    # --- Track 6: Slow-scale 1.28s session stability & speaker clustering ---
    t6_rows = _load_jsonl(bench_dir / "track6_slow_profile_emotion/manifest.jsonl")
    t6_slow_means, t6_stabs, t6_spk_y = [], [], []
    t6_spks = sorted({r["spk_id"] for r in t6_rows})
    for r in t6_rows:
        f = extract_clip_features(model, mel_fe, r["audio_path"], device)
        zs = f["z_slow_seq"]
        if zs.size(0) >= 2:
            zs_n = F.normalize(zs, dim=-1)
            cos_adj = float((zs_n[1:] * zs_n[:-1]).sum(dim=-1).mean().item())
            t6_stabs.append(cos_adj)
            t6_slow_means.append(zs.mean(dim=0))
            t6_spk_y.append(t6_spks.index(r["spk_id"]))
    results["tracks"]["track6"] = {
        "num_samples": len(t6_rows),
        "slow_step_cosine_stability": round(float(np.mean(t6_stabs)) if t6_stabs else 0.0, 4),
        "z_slow_spk_probe": run_leakage_probe(torch.stack(t6_slow_means), torch.tensor(t6_spk_y), len(t6_spks))
        if t6_slow_means
        else {},
    }

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate frozen Duplex-JEPA baseline on Duplex-World-Bench v0.1.0")
    ap.add_argument("--bench-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--init-ckpt", type=str, default=os.environ.get("INIT_ENCODER_CKPT", ""))
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DuplexJEPAConfig.from_yaml(args.config)
    report = evaluate_all_tracks(args.bench_dir, cfg, args.init_ckpt, device)
    txt = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
