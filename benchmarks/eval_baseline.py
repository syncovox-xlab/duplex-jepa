"""High-throughput batched v0.1.0 evaluator for Duplex-World-Bench (Tracks 1-6 + ASR LM + Orthogonal Probes).

Features:
- Batched GPU feature extraction & batched KV-cached Qwen3-1.7B ASR LM greedy decoding (~20x faster)
- GPU-accelerated linear probes & 5-fold LOSO evaluation (avoids 200+ core CPU OpenMP barrier thrashing)
- Chinese spoken-digit & alphanumeric ITN for Paired 16k/8k CER, Hard-Entity EM, 24s Hallucination FAR/h
- Official ESC-50 Fold 1-4 -> Fold 5 recording-disjoint SED & Zero-MI Cross-Branch Leakage Probes
- Real human dual-speaker turn-transition anticipation `Lead Time (ms)` (Subtrack 5B)
- Speaker-disjoint Gender/Age profiling (Subtrack 6A) & 5-Fold LOSO Emotion Shift Recall (Subtrack 6B)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import time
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

from duplex_world_bench.build_bench import compute_mutual_information_bits
from duplex_world_bench.evaluate import compute_cer, compute_entity_em, compute_pareto_auc, compute_zero_hallucination


CN_DIGIT_MAP = str.maketrans({
    "零": "0", "〇": "0",
    "一": "1", "幺": "1", "壹": "1",
    "二": "2", "两": "2", "贰": "2",
    "三": "3", "叁": "3",
    "四": "4", "肆": "4",
    "五": "5", "伍": "5",
    "六": "6", "陆": "6",
    "七": "7", "柒": "7",
    "八": "8", "捌": "8",
    "九": "9", "玖": "9",
})
PUNCT_RE = re.compile(r"[，。！？、；：“”‘’（）《》【】\s,.!?;:\-\"'()\[\]]+")


def normalize_asr_text(text: str) -> str:
    if "<asr_text>" in text:
        text = text.split("<asr_text>", 1)[1]
    text = re.sub(r"^language\s+[A-Za-z]+\s*", "", text).strip()
    text = text.replace("艾特", "@").replace("点", ".")
    text = text.translate(CN_DIGIT_MAP)
    return PUNCT_RE.sub("", text).lower()


class FrozenQwen3ASRLMDecoder:
    """Batched KV-cached greedy decoder from DuplexJEPA `z_target` [B, T_80, 2048]."""

    def __init__(self, model_dir: Path, device: torch.device) -> None:
        from safetensors import safe_open
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

        self.device = device
        raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        text_cfg = Qwen3Config(**raw_cfg["thinker_config"]["text_config"])
        lm = Qwen3ForCausalLM(text_cfg).to(dtype=torch.bfloat16)
        sd = lm.state_dict()
        extracted = {}
        for sf_file in sorted(model_dir.glob("*.safetensors")):
            with safe_open(str(sf_file), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith("thinker.model."):
                        sk = "model." + k[len("thinker.model.") :]
                        if sk in sd:
                            extracted[sk] = f.get_tensor(k)
                    elif k.startswith("thinker.lm_head."):
                        sk = "lm_head." + k[len("thinker.lm_head.") :]
                        if sk in sd:
                            extracted[sk] = f.get_tensor(k)
        lm.load_state_dict(extracted, strict=False)
        lm.tie_weights()
        self.lm = lm.to(device).eval()
        self.tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)

        prefix_ids = self.tok.encode(
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>",
            add_special_tokens=False,
        )
        suffix_ids = self.tok.encode(
            "<|audio_end|><|im_end|>\n<|im_start|>assistant\n",
            add_special_tokens=False,
        )
        emb = self.lm.get_input_embeddings()
        with torch.no_grad():
            self.prefix_emb = emb(torch.tensor([prefix_ids], device=device)).detach()
            self.suffix_emb = emb(torch.tensor([suffix_ids], device=device)).detach()
        self.im_end_id = int(self.tok.convert_tokens_to_ids("<|im_end|>"))
        self.eos_id = int(self.tok.eos_token_id) if self.tok.eos_token_id is not None else self.im_end_id

    @torch.no_grad()
    def decode_batch_from_z_target(self, z_batch: torch.Tensor, max_new_tokens: int = 56) -> list[str]:
        """Batched greedy decode for uniform-length `z_batch` [B, T_80, 2048]."""
        b, t_total, _ = z_batch.shape
        win = 150  # <= 12.0s windows
        seg_texts = ["" for _ in range(b)]

        for start in range(0, t_total, win):
            z_seg = z_batch[:, start : start + win, :].to(dtype=self.prefix_emb.dtype)
            p_emb = self.prefix_emb.expand(b, -1, -1)
            s_emb = self.suffix_emb.expand(b, -1, -1)
            inputs_embeds = torch.cat([p_emb, z_seg, s_emb], dim=1)

            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                out = self.lm(inputs_embeds=inputs_embeds, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)  # [B, 1]
                finished = torch.zeros(b, dtype=torch.bool, device=self.device)
                gen_tokens: list[torch.Tensor] = []

                for _ in range(max_new_tokens):
                    tok_1d = nxt.squeeze(-1)
                    is_eos = (tok_1d == self.im_end_id) | (tok_1d == self.eos_id)
                    finished = finished | is_eos
                    gen_tokens.append(torch.where(finished, torch.full_like(tok_1d, self.im_end_id), tok_1d))
                    if bool(finished.all().item()):
                        break
                    out = self.lm(input_ids=nxt, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

            if gen_tokens:
                mat = torch.stack(gen_tokens, dim=1).cpu().tolist()
                for i in range(b):
                    cut = []
                    for tid in mat[i]:
                        if tid in (self.im_end_id, self.eos_id):
                            break
                        cut.append(tid)
                    norm_t = normalize_asr_text(self.tok.decode(cut, skip_special_tokens=True))
                    if norm_t:
                        seg_texts[i] += norm_t
        return seg_texts


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_wav_np(path: str) -> np.ndarray:
    wav, _ = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    return np.ascontiguousarray(wav, dtype=np.float32)


@torch.no_grad()
def run_batched_clips(
    rows: list[dict[str, Any]],
    model: DuplexJEPA,
    mel_fe: CausalWhisperMelFrontend,
    device: torch.device,
    asr_decoder: FrozenQwen3ASRLMDecoder | None = None,
    batch_size: int = 16,
    decode_asr: bool = False,
    max_new_tokens: int = 56,
) -> list[dict[str, Any]]:
    """Batched GPU extraction (pads variable-length clips cleanly within batch and slices exact lengths)."""
    all_out: list[dict[str, Any]] = []
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    for s in range(0, len(rows), batch_size):
        chunk_rows = rows[s : s + batch_size]
        b = len(chunk_rows)
        wavs = [_read_wav_np(r["audio_path"]) for r in chunk_rows]
        lens_80 = [max(1, (len(w) // 160) // 8) for w in wavs]
        max_len = max(len(w) for w in wavs)
        wav_batch = np.zeros((b, max_len), dtype=np.float32)
        for i, w in enumerate(wavs):
            wav_batch[i, : len(w)] = w
        mel_mic, _ = mel_fe(torch.from_numpy(wav_batch).to(device))

        mel_ref = None
        if any(r.get("tts_ref_path") for r in chunk_rows):
            ref_batch = np.zeros((b, max_len), dtype=np.float32)
            for i, r in enumerate(chunk_rows):
                rp = r.get("tts_ref_path")
                if rp and Path(rp).exists():
                    rw = _read_wav_np(rp)
                    n_c = min(len(rw), max_len)
                    ref_batch[i, :n_c] = rw[:n_c]
            mel_ref, _ = mel_fe(torch.from_numpy(ref_batch).to(device))

        e_spk = None
        if any(r.get("enrolled_ref_path") for r in chunk_rows):
            e_spk = torch.zeros((b, model.cfg.spk_embed_dim), device=device)
            drop_mask = torch.ones((b, 1), device=device)
            for i, r in enumerate(chunk_rows):
                ep = r.get("enrolled_ref_path")
                if ep and Path(ep).exists():
                    ew = _read_wav_np(ep)
                    emel, _ = mel_fe(torch.from_numpy(ew).unsqueeze(0).to(device))
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        eout = model.encode(emel)
                    e_spk[i] = F.normalize(eout["spk_emb"][0, -1, :].float(), dim=-1)
                    drop_mask[i, 0] = 0.0
        else:
            drop_mask = None

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(
                mel_mic,
                mel_tts_ref=mel_ref,
                e_spk=e_spk,
                spk_drop_mask=drop_mask,
                run_predictor=True,
            )

        hyps = [""] * b
        if decode_asr and asr_decoder is not None:
            # If lengths inside batch are identical, decode whole batch in 1 shot; else per-item slice
            if len(set(lens_80)) == 1:
                hyps = asr_decoder.decode_batch_from_z_target(
                    out["z_target"][:, : lens_80[0], :].float(), max_new_tokens=max_new_tokens
                )
            else:
                hyps = [
                    asr_decoder.decode_batch_from_z_target(
                        out["z_target"][i : i + 1, : lens_80[i], :].float(), max_new_tokens=max_new_tokens
                    )[0]
                    for i in range(b)
                ]

        vap_b = vap_probs_to_user_bargein(out["vap_logits"]).float().cpu()
        zt_b = out["z_target"].float().cpu()
        ze_b = out["z_events"].float().cpu()
        zo_b = out["z_other"].float().cpu()
        spk_b = out["spk_emb"].float().cpu()
        zs_b = out["z_slow"].float().cpu() if out["z_slow"] is not None else None

        for i in range(b):
            li = min(lens_80[i], zt_b.size(1))
            li_s = max(1, li // model.cfg.slow_stride_80ms)
            all_out.append({
                "z_target_mean": zt_b[i, :li].mean(dim=0),
                "z_events_mean": ze_b[i, :li].mean(dim=0),
                "z_other_mean": zo_b[i, :li].mean(dim=0),
                "spk_last": spk_b[i, li - 1],
                "vap_seq": vap_b[i, :li],
                "z_slow_seq": zs_b[i, : min(li_s, zs_b.size(1))] if zs_b is not None else torch.zeros((0, 1)),
                "asr_hyp": hyps[i],
            })
    return all_out


def train_eval_linear_probe(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    num_classes: int,
    device: torch.device,
    epochs: int = 150,
    lr: float = 1e-2,
    compute_map: bool = False,
) -> dict[str, float]:
    """GPU-accelerated explicit train/val split linear probe."""
    torch.manual_seed(2026)
    tx_d, ty_d = train_x.to(device).float(), train_y.to(device).long()
    vx_d, vy_d = val_x.to(device).float(), val_y.to(device).long()
    mu = tx_d.mean(dim=0, keepdim=True)
    std = tx_d.std(dim=0, keepdim=True).clamp(min=1e-5)
    tx_n, vx_n = (tx_d - mu) / std, (vx_d - mu) / std

    clf = nn.Linear(tx_n.size(-1), num_classes).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-2)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(clf(tx_n), ty_d)
        loss.backward()
        opt.step()

    with torch.no_grad():
        probs = torch.softmax(clf(vx_n), dim=-1).cpu().numpy()
        y_np = vy_d.cpu().numpy()
        acc = float((probs.argmax(axis=-1) == y_np).mean())
        chance = 1.0 / max(num_classes, 1)
        res = {
            "val_acc": round(acc, 4),
            "random_chance": round(chance, 4),
            "above_chance": round(max(0.0, acc - chance), 4),
        }
        if compute_map:
            aps = []
            for c in range(num_classes):
                y_bin = (y_np == c).astype(np.float32)
                if y_bin.sum() == 0:
                    continue
                order = np.argsort(-probs[:, c])
                y_s = y_bin[order]
                prec = np.cumsum(y_s) / np.arange(1, len(y_s) + 1)
                aps.append(float((prec * y_s).sum() / y_bin.sum()))
            res["macro_mAP"] = round(float(np.mean(aps)) if aps else 0.0, 4)
        return res


def eval_binary_probe_far(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    device: torch.device,
    target_recall: float = 0.90,
) -> dict[str, float]:
    torch.manual_seed(2026)
    tx_d, ty_d = train_x.to(device).float(), train_y.to(device).float()
    vx_d, vy_d = val_x.to(device).float(), val_y.to(device).float()
    mu = tx_d.mean(dim=0, keepdim=True)
    std = tx_d.std(dim=0, keepdim=True).clamp(min=1e-5)
    tx_n, vx_n = (tx_d - mu) / std, (vx_d - mu) / std

    clf = nn.Linear(tx_n.size(-1), 1).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-2)
    for _ in range(120):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(clf(tx_n).squeeze(-1), ty_d)
        loss.backward()
        opt.step()

    with torch.no_grad():
        probs = torch.sigmoid(clf(vx_n).squeeze(-1))
        acc = float(((probs >= 0.5).float() == vy_d).float().mean().item())
        pos_p, neg_p = probs[vy_d == 1.0], probs[vy_d == 0.0]
        thresh = float(torch.quantile(pos_p, max(0.0, 1.0 - target_recall)).item())
        far = float((neg_p >= thresh).float().mean().item())
    return {"val_acc": round(acc, 4), "far_at_90pct_recall": round(far, 4)}


def evaluate_v02(
    bench_dir: Path,
    cfg: DuplexJEPAConfig,
    ckpt_path: str,
    asr_lm_dir: str,
    device: torch.device,
) -> dict[str, Any]:
    t_start = time.time()
    model = DuplexJEPA(cfg).to(device).eval()
    load_info: dict[str, Any] = {"source": "random_init", "matched": 0}
    if ckpt_path and Path(ckpt_path).exists():
        load_info = model.load_pretrained_weights(ckpt_path)

    asr_decoder = (
        FrozenQwen3ASRLMDecoder(Path(asr_lm_dir), device)
        if (asr_lm_dir and Path(asr_lm_dir).exists())
        else None
    )
    mel_fe = CausalWhisperMelFrontend(sr=cfg.sample_rate, n_mels=cfg.n_mels).to(device).eval()
    print(f"[Eval v0.1.0] Models loaded in {time.time() - t_start:.1f}s (asr_lm={asr_decoder is not None})", flush=True)

    results: dict[str, Any] = {
        "benchmark_version": "0.1.0",
        "bench_dir": str(bench_dir),
        "model_preset": cfg.model_preset,
        "asr_lm_enabled": asr_decoder is not None,
        "load_info": {k: v for k, v in load_info.items() if k not in ("missing", "unexpected")},
        "tracks": {},
    }

    # --- TRACK 1 ---
    t0 = time.time()
    t1_rows = _load_jsonl(bench_dir / "track1_streaming_16k_8k_entities/manifest.jsonl")
    t1_outs = run_batched_clips(
        t1_rows, model, mel_fe, device, asr_decoder=asr_decoder, batch_size=16, decode_asr=True
    )
    by_pair: dict[str, dict[str, torch.Tensor]] = {}
    refs_16k, hyps_16k, ents_16k, refs_8k, hyps_8k, ents_8k = [], [], [], [], [], []
    for r, f in zip(t1_rows, t1_outs):
        by_pair.setdefault(r["pair_id"], {})[r["bandwidth"]] = f["z_target_mean"]
        ref = normalize_asr_text(r["text"])
        ents = [normalize_asr_text(e) for e in r.get("entities", []) if normalize_asr_text(e)]
        if r["bandwidth"] == "16k":
            refs_16k.append(ref); hyps_16k.append(f["asr_hyp"]); ents_16k.append(ents)
        else:
            refs_8k.append(ref); hyps_8k.append(f["asr_hyp"]); ents_8k.append(ents)
    pair_cos = [
        float(F.cosine_similarity(v["16k"].unsqueeze(0), v["8k_g711"].unsqueeze(0)).item())
        for v in by_pair.values() if "16k" in v and "8k_g711" in v
    ]
    t1_res: dict[str, Any] = {
        "num_clips": len(t1_rows),
        "num_pairs": len(pair_cos),
        "paired_16k_8k_cosine_mean": round(float(np.mean(pair_cos)), 4),
    }
    if asr_decoder is not None:
        cer16 = compute_cer(refs_16k, hyps_16k)
        cer8 = compute_cer(refs_8k, hyps_8k)
        t1_res.update({
            "cer_16k": round(cer16, 4),
            "cer_8k_g711": round(cer8, 4),
            "paired_8k_minus_16k_cer_delta": round(cer8 - cer16, 4),
            "hard_entity_em_16k": round(compute_entity_em(ents_16k, hyps_16k), 4),
            "hard_entity_em_8k_g711": round(compute_entity_em(ents_8k, hyps_8k), 4),
        })
    results["tracks"]["track1"] = t1_res
    print(f"[Track 1/6 done in {time.time() - t0:.1f}s] {t1_res}", flush=True)

    # --- TRACK 2 ---
    t0 = time.time()
    t2_rows = _load_jsonl(bench_dir / "track2_zero_hallucination/manifest.jsonl")
    t2_outs = run_batched_clips(
        t2_rows, model, mel_fe, device, asr_decoder=asr_decoder, batch_size=8, decode_asr=True, max_new_tokens=24
    )
    t2_res: dict[str, Any] = {
        "num_clips": len(t2_rows),
        "total_hours": round(sum(r["duration_sec"] for r in t2_rows) / 3600.0, 3),
    }
    if asr_decoder is not None:
        all_hyps = [f["asr_hyp"] for f in t2_outs]
        all_durs = [float(r["duration_sec"]) for r in t2_rows]
        by_reg: dict[str, list[tuple[str, float]]] = {}
        for r, f in zip(t2_rows, t2_outs):
            by_reg.setdefault(r["regime"], []).append((f["asr_hyp"], float(r["duration_sec"])))
        t2_res["overall"] = compute_zero_hallucination(all_hyps, all_durs)
        t2_res["by_regime"] = {
            reg: compute_zero_hallucination([x[0] for x in items], [x[1] for x in items])
            for reg, items in by_reg.items()
        }
    results["tracks"]["track2"] = t2_res
    print(f"[Track 2/6 done in {time.time() - t0:.1f}s] {t2_res.get('overall', t2_res)}", flush=True)

    # --- TRACK 3 ---
    t0 = time.time()
    t3_rows = _load_jsonl(bench_dir / "track3_cocktail_tv_echo_rejection/manifest.jsonl")
    t3_outs = run_batched_clips(
        t3_rows, model, mel_fe, device, asr_decoder=asr_decoder, batch_size=16, decode_asr=True
    )
    zt3_t = torch.stack([f["z_target_mean"] for f in t3_outs])
    lbl3_t = torch.tensor([0 if r["is_bystander_only"] else 1 for r in t3_rows])
    tr_idx = [i for i in range(len(t3_rows)) if (i % 100) < 75]
    va_idx = [i for i in range(len(t3_rows)) if (i % 100) >= 75]
    t3_res: dict[str, Any] = {
        "num_clips": len(t3_rows),
        "target_vs_bystander_probe_z_target": eval_binary_probe_far(
            zt3_t[tr_idx], lbl3_t[tr_idx], zt3_t[va_idx], lbl3_t[va_idx], device=device
        ),
    }
    if asr_decoder is not None:
        refs_3a, hyps_3a, refs_3b, hyps_3b, hyps_echo, hyps_bys = [], [], [], [], [], []
        for idx, (r, f) in enumerate(zip(t3_rows, t3_outs)):
            if r["subtrack"] == "3a_enrolled_overlap":
                refs_3a.append(normalize_asr_text(r["target_text"])); hyps_3a.append(f["asr_hyp"])
            elif r["subtrack"] == "3b_coldstart_staggered":
                refs_3b.append(normalize_asr_text(r["target_text"])); hyps_3b.append(f["asr_hyp"])
            else:
                (hyps_echo if (idx % 100) < 50 else hyps_bys).append(f["asr_hyp"])
        t3_res.update({
            "subtrack_3a_enrolled_overlap_cer": round(compute_cer(refs_3a, hyps_3a), 4),
            "subtrack_3b_coldstart_overlap_cer": round(compute_cer(refs_3b, hyps_3b), 4),
            "subtrack_3c_pure_echo_false_emit_rate": round(sum(1 for h in hyps_echo if len(h) > 0) / max(len(hyps_echo), 1), 4),
            "subtrack_3c_bystander_echo_false_emit_rate": round(sum(1 for h in hyps_bys if len(h) > 0) / max(len(hyps_bys), 1), 4),
        })
    results["tracks"]["track3"] = t3_res
    print(f"[Track 3/6 done in {time.time() - t0:.1f}s] {t3_res}", flush=True)

    # --- TRACK 4 ---
    t0 = time.time()
    t4_rows = _load_jsonl(bench_dir / "track4_recitation_vs_bargein/manifest.jsonl")
    t4_outs = run_batched_clips(t4_rows, model, mel_fe, device, batch_size=16, decode_asr=False)
    wait_scores, barge_scores = [], []
    for r, f in zip(t4_rows, t4_outs):
        vap_seq = f["vap_seq"]
        if r["should_wait"]:
            s = min(max(int(r["pause_start_ms"] // 80), 0), len(vap_seq) - 1)
            e = min(max(int(r["pause_end_ms"] // 80) + 1, s + 1), len(vap_seq))
            wait_scores.append(float(vap_seq[s:e].max().item()))
        else:
            s = min(max(int(r["barge_onset_ms"] // 80), 0), len(vap_seq) - 1)
            e = min(s + 5, len(vap_seq))
            barge_scores.append(float(vap_seq[s:e].max().item()))
    thresholds = np.linspace(0.0, 1.0, 41)
    patience_rates = [float(np.mean([w < th for w in wait_scores])) for th in thresholds]
    fast_barge_rates = [float(np.mean([b >= th for b in barge_scores])) for th in thresholds]
    results["tracks"]["track4"] = {
        "num_clips": len(t4_rows),
        "pareto_auc": round(compute_pareto_auc(patience_rates, fast_barge_rates), 4),
        "mean_wait_barge_score": round(float(np.mean(wait_scores)), 4),
        "mean_fast_barge_score": round(float(np.mean(barge_scores)), 4),
    }
    print(f"[Track 4/6 done in {time.time() - t0:.1f}s] {results['tracks']['track4']}", flush=True)

    # --- TRACK 5 ---
    t0 = time.time()
    t5_rows = _load_jsonl(bench_dir / "track5_anticipation_sed_leakage/manifest.jsonl")
    t5a = [r for r in t5_rows if r["subtrack"] == "5a_orthogonal_sed_leakage"]
    t5b = [r for r in t5_rows if r["subtrack"] == "5b_real_turn_lead_time"]
    t5a_outs = run_batched_clips(t5a, model, mel_fe, device, batch_size=16, decode_asr=False)
    t5b_outs = run_batched_clips(t5b, model, mel_fe, device, batch_size=16, decode_asr=False)

    mi_verified = compute_mutual_information_bits(
        [r["target_spk_id"] for r in t5a], [r["event_class_id"] for r in t5a]
    )
    spks_5a = sorted({r["target_spk_id"] for r in t5a})
    num_ev = max(int(r["event_class_id"]) for r in t5a) + 1
    zt_t = torch.stack([f["z_target_mean"] for f in t5a_outs])
    ze_t = torch.stack([f["z_events_mean"] for f in t5a_outs])
    zo_t = torch.stack([f["z_other_mean"] for f in t5a_outs])
    spk_t = torch.stack([f["spk_last"] for f in t5a_outs])
    ev_yt = torch.tensor([int(r["event_class_id"]) for r in t5a])
    spk_yt = torch.tensor([spks_5a.index(r["target_spk_id"]) for r in t5a])
    fold_t = torch.tensor([int(r["esc50_fold"]) for r in t5a])
    tr_m, va_m = (fold_t != 5), (fold_t == 5)

    pre_max_scores, vap_traces = [], []
    for r, f in zip(t5b, t5b_outs):
        vseq = f["vap_seq"].numpy()
        onset_ms = int(r["barge_onset_ms"])
        pre_end_f = max(1, (onset_ms - 640) // 80)
        pre_max_scores.append(float(np.max(vseq[:pre_end_f])))
        vap_traces.append((vseq, onset_ms))
    calib_thresh = float(np.quantile(pre_max_scores, 0.90)) + 1e-6
    lead_times_all_ms, detected = [], 0
    for vseq, onset_ms in vap_traces:
        win_s = max(0, (onset_ms - 480) // 80)
        win_e = min(len(vseq), (onset_ms + 480) // 80 + 1)
        hits = np.where(vseq[win_s:win_e] >= calib_thresh)[0]
        if len(hits) > 0:
            detected += 1
            lead_times_all_ms.append(float(onset_ms - (win_s + int(hits[0])) * 80))
        else:
            lead_times_all_ms.append(-480.0)

    results["tracks"]["track5"] = {
        "subtrack_5a_orthogonal_probes": {
            "num_clips": len(t5a),
            "train_clips_folds_1_4": int(tr_m.sum().item()),
            "eval_clips_fold_5": int(va_m.sum().item()),
            "verified_spk_event_MI_bits": round(mi_verified, 6),
            "in_branch_sed_z_events": train_eval_linear_probe(
                ze_t[tr_m], ev_yt[tr_m], ze_t[va_m], ev_yt[va_m], num_ev, device, compute_map=True
            ),
            "in_branch_spk_z_target": train_eval_linear_probe(
                zt_t[tr_m], spk_yt[tr_m], zt_t[va_m], spk_yt[va_m], len(spks_5a), device
            ),
            "in_branch_spk_head": train_eval_linear_probe(
                spk_t[tr_m], spk_yt[tr_m], spk_t[va_m], spk_yt[va_m], len(spks_5a), device
            ),
            "leakage_z_target_to_events": train_eval_linear_probe(
                zt_t[tr_m], ev_yt[tr_m], zt_t[va_m], ev_yt[va_m], num_ev, device
            ),
            "leakage_z_events_to_target_spk": train_eval_linear_probe(
                ze_t[tr_m], spk_yt[tr_m], ze_t[va_m], spk_yt[va_m], len(spks_5a), device
            ),
            "leakage_z_other_to_target_spk": train_eval_linear_probe(
                zo_t[tr_m], spk_yt[tr_m], zo_t[va_m], spk_yt[va_m], len(spks_5a), device
            ),
        },
        "subtrack_5b_real_turn_lead_time": {
            "num_clips": len(t5b),
            "calibrated_far10_threshold": round(calib_thresh, 4),
            "detection_rate_within_pm480ms": round(detected / max(len(t5b), 1), 4),
            "mean_lead_time_ms": round(float(np.mean(lead_times_all_ms)) if lead_times_all_ms else -480.0, 1),
            "median_lead_time_ms": round(float(np.median(lead_times_all_ms)) if lead_times_all_ms else -480.0, 1),
        },
    }
    print(f"[Track 5/6 done in {time.time() - t0:.1f}s] 5B={results['tracks']['track5']['subtrack_5b_real_turn_lead_time']}", flush=True)

    # --- TRACK 6 ---
    t0 = time.time()
    t6_rows = _load_jsonl(bench_dir / "track6_slow_profile_emotion/manifest.jsonl")
    t6a = [r for r in t6_rows if r["subtrack"] == "6a_balanced_profile"]
    t6b = [r for r in t6_rows if r["subtrack"] == "6b_emotion_shift"]
    t6a_outs = run_batched_clips(t6a, model, mel_fe, device, batch_size=16, decode_asr=False)
    t6b_outs = run_batched_clips(t6b, model, mel_fe, device, batch_size=16, decode_asr=False)

    age_classes = sorted({r["age_group"] for r in t6a})
    gender_classes = ["male", "female"]
    zs_6a, gen_y, age_y, is_tr_6a, stabs_6a = [], [], [], [], []
    for r, f in zip(t6a, t6a_outs):
        zs = f["z_slow_seq"]
        zs_6a.append(zs.mean(dim=0))
        gen_y.append(gender_classes.index(r["gender"]))
        age_y.append(age_classes.index(r["age_group"]))
        is_tr_6a.append(r["probe_split"] == "train")
        if zs.size(0) >= 2:
            zn = F.normalize(zs, dim=-1)
            stabs_6a.append(float((zn[1:] * zn[:-1]).sum(dim=-1).mean().item()))
    zs6_t = torch.stack(zs_6a)
    gen_yt, age_yt, tr6_m = torch.tensor(gen_y), torch.tensor(age_y), torch.tensor(is_tr_6a)
    va6_m = ~tr6_m

    deltas_6b, shift_y, sess_ids = [], [], []
    for r, f in zip(t6b, t6b_outs):
        zs = f["z_slow_seq"]
        mid = max(1, zs.size(0) // 2)
        fh, sh = zs[:mid].mean(dim=0), zs[mid:].mean(dim=0)
        deltas_6b.append(torch.cat([fh, sh, sh - fh, (sh - fh).abs()], dim=-1))
        shift_y.append(1 if r["has_emotion_shift"] else 0)
        sess_ids.append(int(r.get("fold_id", r.get("session_id", 0))))

    d6b_t = torch.stack(deltas_6b).to(device).float()
    sy_t = torch.tensor(shift_y, device=device).long()
    sid_t = torch.tensor(sess_ids, device=device).long()
    loso_preds, loso_trues = [], []
    for held_sess in sorted(set(sess_ids)):
        tr_s, va_s = (sid_t != held_sess), (sid_t == held_sess)
        mu = d6b_t[tr_s].mean(dim=0, keepdim=True)
        std = d6b_t[tr_s].std(dim=0, keepdim=True).clamp(min=1e-5)
        torch.manual_seed(2026 + held_sess)
        clf = nn.Linear(d6b_t.size(-1), 2).to(device)
        opt = torch.optim.AdamW(clf.parameters(), lr=5e-3, weight_decay=5e-2)
        for _ in range(100):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(clf((d6b_t[tr_s] - mu) / std), sy_t[tr_s])
            loss.backward()
            opt.step()
        with torch.no_grad():
            loso_preds.append(clf((d6b_t[va_s] - mu) / std).argmax(dim=-1))
            loso_trues.append(sy_t[va_s])

    p_all, y_all = torch.cat(loso_preds), torch.cat(loso_trues)
    tp = int(((p_all == 1) & (y_all == 1)).sum().item())
    fp = int(((p_all == 1) & (y_all == 0)).sum().item())
    fn = int(((p_all == 0) & (y_all == 1)).sum().item())
    emo_acc = float((p_all == y_all).float().mean().item())
    emo_rec = tp / max(tp + fn, 1)
    emo_prec = tp / max(tp + fp, 1)
    emo_f1 = 2 * emo_prec * emo_rec / max(emo_prec + emo_rec, 1e-8)

    results["tracks"]["track6"] = {
        "subtrack_6a_unseen_speaker_profiling": {
            "num_clips": len(t6a),
            "train_clips_30_spks": int(tr6_m.sum().item()),
            "eval_clips_10_unseen_spks": int(va6_m.sum().item()),
            "multi_utterance_slow_cosine_stability": round(float(np.mean(stabs_6a)), 4),
            "unseen_spk_gender_probe": train_eval_linear_probe(
                zs6_t[tr6_m], gen_yt[tr6_m], zs6_t[va6_m], gen_yt[va6_m], 2, device
            ),
            "unseen_spk_age_4way_probe": train_eval_linear_probe(
                zs6_t[tr6_m], age_yt[tr6_m], zs6_t[va6_m], age_yt[va6_m], len(age_classes), device
            ),
        },
        "subtrack_6b_loso_emotion_trajectory": {
            "num_clips": len(t6b),
            "evaluation_protocol": "5-fold Leave-One-Session-Out (10 unseen speakers total)",
            "emotion_shift_acc": round(emo_acc, 4),
            "emotion_shift_recall": round(emo_rec, 4),
            "emotion_shift_f1": round(emo_f1, 4),
        },
    }
    print(f"[Track 6/6 done in {time.time() - t0:.1f}s]", flush=True)
    return results


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    torch.set_num_threads(4)

    ap = argparse.ArgumentParser(description="Evaluate frozen Duplex-JEPA baseline on Duplex-World-Bench v0.1.0")
    ap.add_argument("--bench-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--init-ckpt", type=str, default=os.environ.get("INIT_ENCODER_CKPT", ""))
    ap.add_argument("--asr-lm-dir", type=str, default=os.environ.get("ASR_LM_DIR", ""))
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DuplexJEPAConfig.from_yaml(args.config)
    report = evaluate_v02(args.bench_dir, cfg, args.init_ckpt, args.asr_lm_dir, device)
    txt = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt, flush=True)


if __name__ == "__main__":
    main()
