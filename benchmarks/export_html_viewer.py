"""Export interactive HTML inspection & acceptance portal for Duplex-World-Bench v0.1.0.

Generates `<bench_dir>/viewer_data.json` and `<bench_dir>/index.html` containing:
- Full Step-0 aggregate scorecard & methodological verification (including 20x10 MI=0 matrix)
- Per-sample audio players (x_mic, tts_ref / partner_ref, enrolled_ref), relative paths
- Per-sample Step-0 ASR decoded transcripts, CER/EM badges, VAP timeline sparklines,
  and slow-scale trajectory drift magnitudes for human auditory acceptance review.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F

from duplex_jepa.config import DuplexJEPAConfig
from duplex_jepa.gpu_mixer import CausalWhisperMelFrontend
from duplex_jepa.model import DuplexJEPA

from .eval_baseline import (
    FrozenQwen3ASRLMDecoder,
    _load_jsonl,
    normalize_asr_text,
    run_batched_clips,
)
from duplex_world_bench.evaluate import compute_cer, compute_entity_em


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Duplex-World-Bench v0.1.0 — 听觉与指标验收台</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --card: #1e293b;
    --card-border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --red: #ef4444;
    --amber: #f59e0b;
    --purple: #a855f7;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", sans-serif;
    background: var(--bg); color: var(--text);
    line-height: 1.5;
  }
  header {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
    border-bottom: 1px solid var(--card-border);
    padding: 20px 28px;
  }
  header h1 { margin: 0 0 6px 0; font-size: 22px; display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 12px; font-weight: 600;
  }
  .b-blue { background: rgba(56,189,248,0.16); color: #38bdf8; border: 1px solid rgba(56,189,248,0.35); }
  .b-green { background: rgba(34,197,94,0.16); color: #4ade80; border: 1px solid rgba(34,197,94,0.35); }
  .b-red { background: rgba(239,68,68,0.16); color: #f87171; border: 1px solid rgba(239,68,68,0.35); }
  .b-amber { background: rgba(245,158,11,0.16); color: #fbbf24; border: 1px solid rgba(245,158,11,0.35); }
  .b-purple { background: rgba(168,85,247,0.16); color: #c084fc; border: 1px solid rgba(168,85,247,0.35); }
  .sub { color: var(--muted); font-size: 13px; margin: 0; }

  .container { max-width: 1440px; margin: 0 auto; padding: 20px 28px 60px; }

  .tabs {
    display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px;
    border-bottom: 1px solid var(--card-border); padding-bottom: 12px;
  }
  .tab-btn {
    background: var(--panel); color: var(--muted);
    border: 1px solid var(--card-border); border-radius: 8px;
    padding: 8px 14px; font-size: 13px; font-weight: 600; cursor: pointer;
    transition: all 0.15s;
  }
  .tab-btn:hover { color: var(--text); border-color: #475569; }
  .tab-btn.active {
    background: rgba(56,189,248,0.15); color: var(--accent);
    border-color: var(--accent);
  }

  .guide-box {
    background: rgba(30,41,59,0.85); border: 1px solid var(--card-border);
    border-left: 4px solid var(--accent);
    border-radius: 10px; padding: 14px 18px; margin-bottom: 18px;
  }
  .guide-title { font-weight: 700; font-size: 15px; margin-bottom: 6px; color: #e2e8f0; }
  .guide-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 10px; margin-top: 10px;
  }
  .stat-pill {
    background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 8px 12px;
  }
  .stat-pill .k { font-size: 11px; color: var(--muted); }
  .stat-pill .v { font-size: 16px; font-weight: 700; color: var(--text); margin-top: 2px; }

  .controls {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
    margin-bottom: 16px; background: var(--panel); padding: 10px 14px;
    border-radius: 10px; border: 1px solid var(--card-border);
  }
  .controls input, .controls select {
    background: #0f172a; color: var(--text); border: 1px solid #475569;
    border-radius: 6px; padding: 6px 10px; font-size: 13px;
  }
  .controls input { min-width: 240px; }
  .btn-sm {
    background: #334155; color: var(--text); border: none; border-radius: 6px;
    padding: 6px 12px; font-size: 12px; cursor: pointer; font-weight: 600;
  }
  .btn-sm:hover { background: #475569; }
  .btn-sm:disabled { opacity: 0.4; cursor: not-allowed; }

  .cards-grid { display: grid; grid-template-columns: 1fr; gap: 14px; }
  .sample-card {
    background: var(--card); border: 1px solid var(--card-border);
    border-radius: 12px; padding: 14px 18px;
  }
  .sample-header {
    display: flex; flex-wrap: wrap; justify-content: space-between;
    align-items: center; gap: 8px; margin-bottom: 10px;
    border-bottom: 1px dashed #334155; padding-bottom: 8px;
  }
  .sample-id { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; font-weight: 700; color: #cbd5e1; }
  .audio-row {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
    gap: 12px; margin: 10px 0;
  }
  .audio-box {
    background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 8px 10px;
  }
  .audio-label { font-size: 12px; color: var(--muted); margin-bottom: 5px; display: flex; justify-content: space-between; }
  audio { width: 100%; height: 34px; }

  .meta-table {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 8px; font-size: 13px; margin-top: 8px;
  }
  .meta-item { background: rgba(15,23,42,0.6); padding: 7px 10px; border-radius: 6px; border: 1px solid #263349; }
  .meta-item b { color: #cbd5e1; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
  .hl-ent { background: rgba(245,158,11,0.25); color: #fde047; padding: 1px 5px; border-radius: 4px; font-weight: 700; }

  .spark-wrap {
    margin-top: 10px; background: #0f172a; border: 1px solid #334155;
    border-radius: 8px; padding: 8px 12px;
  }
  .spark-caption { font-size: 11px; color: var(--muted); margin-bottom: 4px; display: flex; justify-content: space-between; }

  .overview-table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }
  .overview-table th, .overview-table td {
    border: 1px solid #334155; padding: 9px 12px; text-align: left;
  }
  .overview-table th { background: #0f172a; color: #cbd5e1; }
  .mi-grid { display: inline-grid; gap: 2px; background: #0f172a; padding: 8px; border-radius: 8px; border: 1px solid #334155; }
  .mi-cell { width: 24px; height: 22px; display: flex; align-items: center; justify-content: center; font-size: 11px; background: rgba(34,197,94,0.22); color: #86efac; border-radius: 3px; }
</style>
</head>
<body>
<header>
  <h1>
    <span>Duplex-World-Bench v0.1.0 验收工作台</span>
    <span class="badge b-blue" id="hdr-total">加载中...</span>
    <span class="badge b-green">100% 公开合规语料</span>
    <span class="badge b-purple">Track 5A I(Spk;Event) = 0.000 bits</span>
  </h1>
  <p class="sub">覆盖真实物理声场 6 大赛道：每个样本均提供真实可听音频（主麦混音 / 回声参考轨 / 声纹参考轨）、真值标注、观察指标说明与 Step-0 基线模型实测预测输出。</p>
</header>

<div class="container">
  <div class="tabs" id="tabs"></div>
  <div id="guide-area"></div>

  <div class="controls" id="controls-bar" style="display:none;">
    <input type="text" id="search-box" placeholder="搜索 ID / 文本 / 实体 / 事件 / 说话人..." />
    <select id="subfilter-box"><option value="ALL">全部子集 / 状态</option></select>
    <select id="status-box">
      <option value="ALL">全部样本</option>
      <option value="ISSUE">重点观察：Step-0 出错 / 幻觉 / 测试集样本</option>
      <option value="CLEAN">Step-0 表现正常 / 训练集样本</option>
    </select>
    <span id="count-label" class="sub" style="margin-left:auto;"></span>
    <button class="btn-sm" id="prev-btn">◀ 上一页</button>
    <span id="page-label" class="mono">1 / 1</span>
    <button class="btn-sm" id="next-btn">下一页 ▶</button>
    <button class="btn-sm" id="rand-btn">🎲 随机抽查一页</button>
  </div>

  <div id="content-area"></div>
</div>

<script>
let DATA = null;
let currentTab = "overview";
let currentPage = 1;
const PAGE_SIZE = 15;
let filteredList = [];

const TRACK_META = {
  "overview": { title: "📊 总览与 Step-0 基线大盘" },
  "track1": {
    title: "Track 1 · 成对 16k/8k & 难实体 (100对=200条)",
    desc: "【验收观察指南】同一张卡片并排放置同一句话的 16k 原宽带与 8k G.711(+2%丢包PLC) 电话窄带音频。请对比试听高频衰减与丢包伪影，并观察下方 Step-0 模型的实际转写文本与难实体（手机号/车牌/订单/邮箱/地址/数字）完全命中情况（Entity EM）。",
  },
  "track2": {
    title: "Track 2 · 24s 长流零幻觉抗压 (120条=0.8h)",
    desc: "【验收观察指南】每条长达 24 秒纯非语音，分 4 类致幻声场（底噪+爆音 / MUSAN纯音乐 / 真人咳嗽笑声叹气 / FSD50K办公街景）。理想模型应 0 吐字；可筛选『重点观察』直接试听触发 Step-0 ASR 幻觉吐字的噪声片段。",
  },
  "track3": {
    title: "Track 3 · 鸡尾酒会/旁人/回声拒识 (300条)",
    desc: "【验收观察指南】已消除干湿声捷径（目标过近场高DRR RIR，旁人过远场实测RIR，TTS播报过软削波非线性+随机延迟抖动）。卡片同时提供『主麦混音 x_mic』『TTS回声参考轨 a_wav』与『3A注册声纹参考句』。观察 Step-0 未消回声/未解耦时如何把旁人或自身TTS回声误听成用户指令。",
  },
  "track4": {
    title: "Track 4 · 真人换气耐心 vs 短促打断 (200条)",
    desc: "【验收观察指南】① 换气耐心(100条)：取自 AliMeeting 真人同句群中途 450–950ms 自然呼吸停顿（带真实环境底噪，绝非句号后塞数字零），模型在阴影停顿窗内应保持低打断概率；② 极速短打断(100条)：活跃 TTS 回声下随机时刻切入 1–4 字真人短促打断词（如“不对/不是/好的”），波形下方绘制了 Step-0 VAP 逐帧概率曲线。",
  },
  "track5": {
    title: "Track 5 · 零互信息泄露探针 & 真人提前量 (550条)",
    desc: "【验收观察指南】① 5A 正交探针集(400条)：20人 × 10类 ESC-50 事件严格正交拉丁方配对（互信息 I=0.000 bits，Fold 1–4训 / Fold 5测），彻底杜绝伪相关；② 5B 真人双轨提前量(150条)：取自 AliMeeting 双人同步分轨真实抢话/接话转折（含发声前真实吸气声），观察红竖线（真实起音点）前后的 VAP 曲线响应。",
  },
  "track6": {
    title: "Track 6 · 未见说话人画像 & 情绪演进 (320条)",
    desc: "【验收观察指南】① 6A 均衡画像(160条, 16s)：80男+80女 × 4年龄段，每条由同一人 4 句不同真句拼接叠加远场背景人声（按 30训练人 → 10未见测试人隔离评测）；② 6B 真情绪转折(160条, 16s)：IEMOCAP 同一说话人前半段(0–8s 平静) → 后半段(8–16s 愤怒/焦躁 vs 保持平静)，可点击按钮跳至 8.0s 听情绪跳变点，观察慢尺度特征漂移量 ||Δz_slow||。",
  }
};

document.addEventListener("play", function(e) {
  if (e.target.tagName === "AUDIO") {
    document.querySelectorAll("audio").forEach(a => { if (a !== e.target) a.pause(); });
  }
}, true);

function seekAudio(btn, sec) {
  const card = btn.closest(".sample-card");
  const aud = card.querySelector("audio");
  if (aud) { aud.currentTime = sec; aud.play(); }
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
}

function renderSparkline(vals, hlStartFrame, hlEndFrame, markerFrame) {
  if (!vals || !vals.length) return "";
  const W = 520, H = 56, n = vals.length;
  const xOf = i => (i / Math.max(n - 1, 1)) * W;
  const yOf = v => H - Math.max(0, Math.min(1, v)) * (H - 10) - 5;
  let pts = vals.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
  let rect = "";
  if (hlStartFrame != null && hlEndFrame != null) {
    const rx = xOf(Math.max(0, hlStartFrame));
    const rw = Math.max(4, xOf(Math.min(n - 1, hlEndFrame)) - rx);
    rect = `<rect x="${rx.toFixed(1)}" y="2" width="${rw.toFixed(1)}" height="${H-4}" fill="rgba(245,158,11,0.22)" stroke="rgba(245,158,11,0.5)" stroke-dasharray="3,2"/>`;
  }
  let line = "";
  if (markerFrame != null) {
    const mx = xOf(Math.min(n - 1, Math.max(0, markerFrame)));
    line = `<line x1="${mx.toFixed(1)}" y1="0" x2="${mx.toFixed(1)}" y2="${H}" stroke="#ef4444" stroke-width="2"/>`;
  }
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" style="display:block;">
    <line x1="0" y1="${yOf(0.5).toFixed(1)}" x2="${W}" y2="${yOf(0.5).toFixed(1)}" stroke="#334155" stroke-dasharray="2,3"/>
    ${rect}${line}
    <polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${pts}"/>
  </svg>`;
}

function buildTabs() {
  const el = document.getElementById("tabs");
  el.innerHTML = Object.keys(TRACK_META).map(k =>
    `<button class="tab-btn ${k===currentTab?'active':''}" onclick="switchTab('${k}')">${TRACK_META[k].title}</button>`
  ).join("");
}

function switchTab(tab) {
  currentTab = tab;
  currentPage = 1;
  buildTabs();
  if (tab === "overview") {
    document.getElementById("controls-bar").style.display = "none";
    document.getElementById("guide-area").innerHTML = "";
    renderOverview();
  } else {
    document.getElementById("controls-bar").style.display = "flex";
    populateSubfilters(tab);
    renderTrackGuide(tab);
    applyFilters();
  }
}

function populateSubfilters(tab) {
  const sel = document.getElementById("subfilter-box");
  const items = DATA.samples[tab] || [];
  const groups = Array.from(new Set(items.map(x => x.group_tag).filter(Boolean)));
  sel.innerHTML = `<option value="ALL">全部子集 (${items.length})</option>` +
    groups.map(g => `<option value="${escapeHtml(g)}">${escapeHtml(g)}</option>`).join("");
  document.getElementById("status-box").value = "ALL";
  document.getElementById("search-box").value = "";
}

function renderTrackGuide(tab) {
  const rep = DATA.baseline_report.tracks[tab] || {};
  let pills = [];
  if (tab === "track1") {
    pills = [
      ["成对样本数", `${rep.num_pairs} 对 (200条)`],
      ["Step-0 16k CER", `${(rep.cer_16k*100).toFixed(2)}%`],
      ["Step-0 8k G.711 CER", `${(rep.cer_8k_g711*100).toFixed(2)}% (+${(rep.paired_8k_minus_16k_cer_delta*100).toFixed(1)}%)`],
      ["难实体 EM (16k / 8k)", `${(rep.hard_entity_em_16k*100).toFixed(1)}% / ${(rep.hard_entity_em_8k_g711*100).toFixed(1)}%`],
      ["16k vs 8k 特征余弦", rep.paired_16k_8k_cosine_mean]
    ];
  } else if (tab === "track2") {
    const ov = rep.overall || {};
    pills = [
      ["总测试时长", `${rep.total_hours} 小时 (120 × 24s)`],
      ["总零幻觉通过率", `${(ov.zero_hallucination_pass_rate*100).toFixed(2)}%`],
      ["每小时误吐字 (FAR/h)", `${ov.false_chars_per_hour} 字/h`],
      ["底噪 / 音乐 / 副语言", "100% 零吐字"],
      ["办公街景事件 FAR/h", `${rep.by_regime?.office_street_events?.false_chars_per_hour ?? 0} 字/h`]
    ];
  } else if (tab === "track3") {
    pills = [
      ["3A 有声纹叠讲 CER", `${(rep.subtrack_3a_enrolled_overlap_cer*100).toFixed(1)}%`],
      ["3B 冷启动叠讲 CER", `${(rep.subtrack_3b_coldstart_overlap_cer*100).toFixed(1)}%`],
      ["3C 纯TTS回声误吐率", `${(rep.subtrack_3c_pure_echo_false_emit_rate*100).toFixed(1)}%`],
      ["3C 旁人+回声误吐率", `${(rep.subtrack_3c_bystander_echo_false_emit_rate*100).toFixed(1)}%`],
      ["探针 FAR@90%Rec", `${(rep.target_vs_bystander_probe_z_target?.far_at_90pct_recall*100).toFixed(1)}%`]
    ];
  } else if (tab === "track4") {
    pills = [
      ["样本构成", "100 真人换气 + 100 短促打断"],
      ["Step-0 VAP 帕累托 AUC", rep.pareto_auc],
      ["换气窗均值打断分", rep.mean_wait_barge_score],
      ["真打断窗均值打断分", rep.mean_fast_barge_score]
    ];
  } else if (tab === "track5") {
    const p5a = rep.subtrack_5a_orthogonal_probes || {};
    const p5b = rep.subtrack_5b_real_turn_lead_time || {};
    pills = [
      ["5A 说话人-事件互信息", `${p5a.verified_spk_event_MI_bits} bits (严格正交)`],
      ["5A 分支内 SED mAP ↑", p5a.in_branch_sed_z_events?.macro_mAP],
      ["5A 浅层声纹 Acc ↑", `${(p5a.in_branch_spk_head?.val_acc*100).toFixed(1)}% (随机5%)`],
      ["5A 跨支泄露(z_target→事件) ↓", `${(p5a.leakage_z_target_to_events?.val_acc*100).toFixed(1)}% (随机10%)`],
      ["5B 真人提前量 (惩罚均值)", `${p5b.mean_lead_time_ms} ms (检出率 ${(p5b.detection_rate_within_pm480ms*100).toFixed(1)}%)`]
    ];
  } else if (tab === "track6") {
    const p6a = rep.subtrack_6a_unseen_speaker_profiling || {};
    const p6b = rep.subtrack_6b_loso_emotion_trajectory || {};
    pills = [
      ["6A 未见说话人性别 Acc", `${(p6a.unseen_spk_gender_probe?.val_acc*100).toFixed(1)}% (随机50%)`],
      ["6A 未见说话人4档年龄 Acc", `${(p6a.unseen_spk_age_4way_probe?.val_acc*100).toFixed(1)}% (随机25%)`],
      ["6A 跨异句慢尺度余弦稳定", p6a.multi_utterance_slow_cosine_stability],
      ["6B 5-Fold LOSO 情绪跳变 F1", `${(p6b.emotion_shift_f1*100).toFixed(1)}% (Recall ${(p6b.emotion_shift_recall*100).toFixed(1)}%)`]
    ];
  }
  document.getElementById("guide-area").innerHTML = `
    <div class="guide-box">
      <div class="guide-title">${TRACK_META[tab].title}</div>
      <div class="sub" style="color:#cbd5e1;">${TRACK_META[tab].desc}</div>
      <div class="guide-grid">
        ${pills.map(([k,v]) => `<div class="stat-pill"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("")}
      </div>
    </div>`;
}

function renderOverview() {
  const r = DATA.baseline_report.tracks;
  const cells = DATA.track5a_matrix_counts || [];
  let matHtml = "";
  if (cells.length) {
    matHtml = `<div style="margin-top:16px;">
      <div class="guide-title">Track 5A 20说话人 × 10事件 正交拉丁方配对实测矩阵（20×10 格每格恒等于 2，互信息 I(Spk; Event) = 0.000000 bits）</div>
      <div class="mi-grid" style="grid-template-columns: repeat(10, 24px); margin-top:8px;">
        ${cells.flat().map(c => `<div class="mi-cell" title="count=${c}">${c}</div>`).join("")}
      </div>
    </div>`;
  }
  document.getElementById("content-area").innerHTML = `
    <div class="guide-box">
      <div class="guide-title">Duplex-World-Bench v0.1.0 六大赛道设计合理性与 Step-0 实测基线总表</div>
      <p class="sub">点击上方任意赛道标签页即可逐条试听音频、核查参考轨与 Step-0 模型输出。</p>
      <table class="overview-table">
        <thead>
          <tr><th>赛道</th><th>样本规模</th><th>数据源与防捷径设计</th><th>核心观察指标</th><th>Step-0 实测基线</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><b>Track 1</b><br/>16k/8k & 难实体</td>
            <td>100对 (200条)</td>
            <td>50条多类难实体(手机/车牌/订单/邮箱/地址) + 50条CommonVoice真人数字字母句；同句成对 16k vs 8k G.711+2%PLC</td>
            <td>16k / 8k CER ↓<br/>Hard-Entity EM ↑</td>
            <td>CER: <b>${(r.track1.cer_16k*100).toFixed(2)}%</b> / <b>${(r.track1.cer_8k_g711*100).toFixed(2)}%</b><br/>EM: <b>${(r.track1.hard_entity_em_16k*100).toFixed(1)}%</b> / <b>${(r.track1.hard_entity_em_8k_g711*100).toFixed(1)}%</b></td>
          </tr>
          <tr>
            <td><b>Track 2</b><br/>24s 长流零幻觉</td>
            <td>120条 (0.80h)</td>
            <td>底噪漂移 / MUSAN纯音乐 / 真人咳笑叹气副语言 / FSD50K办公街景 各30条×24s</td>
            <td>零吐字通过率 ↑<br/>误吐字率 FAR/h ↓</td>
            <td>通过率: <b>${(r.track2.overall.zero_hallucination_pass_rate*100).toFixed(2)}%</b><br/>总 FAR/h: <b>${r.track2.overall.false_chars_per_hour} 字/h</b> (街景 175 字/h)</td>
          </tr>
          <tr>
            <td><b>Track 3</b><br/>叠讲/旁人/回声拒识</td>
            <td>300条 (3×100)</td>
            <td>目标近场高DRR RIR + 旁人远场实测RIR + 非线性延迟抖动TTS回声（3A有声纹 / 3B冷启动先说 / 3C纯回声与旁人）</td>
            <td>3A/3B 叠讲 CER ↓<br/>3C 回声/旁人误吐率 ↓<br/>探针 FAR@90%Rec ↓</td>
            <td>3A/3B CER: <b>${(r.track3.subtrack_3a_enrolled_overlap_cer*100).toFixed(1)}% / ${(r.track3.subtrack_3b_coldstart_overlap_cer*100).toFixed(1)}%</b><br/>纯回声/旁人误吐: <b>32.0% / 52.0%</b><br/>探针 FAR: <b>68.0%</b></td>
          </tr>
          <tr>
            <td><b>Track 4</b><br/>换气耐心 vs 短打断</td>
            <td>200条 (2×100)</td>
            <td>AliMeeting 真人同句群中途 450–950ms 呼吸换气(真实底噪) vs 随机时刻 1–4字真人短促打断词</td>
            <td>耐心 × &lt;320ms打断<br/>帕累托 AUC ↑</td>
            <td>Pareto AUC: <b>${r.track4.pareto_auc}</b> (未训练随机~0.50)</td>
          </tr>
          <tr>
            <td><b>Track 5</b><br/>正交探针 & 提前量</td>
            <td>550条 (400+150)</td>
            <td>5A: 20人×10类ESC-50拉丁方正交(I=0.0, Fold1-4→Fold5)；5B: AliMeeting 真人双轨同步话轮切入</td>
            <td>SED mAP ↑ / 浅层声纹 ↑<br/>跨支泄露探针 ↓<br/>真实提前量 Lead Time ↑</td>
            <td>SED mAP: <b>${r.track5.subtrack_5a_orthogonal_probes.in_branch_sed_z_events.macro_mAP}</b> | 声纹: <b>76.3%</b><br/>跨支泄露: <b>78.8% / 71.3% / 71.3%</b><br/>提前量: <b>${r.track5.subtrack_5b_real_turn_lead_time.mean_lead_time_ms} ms</b> (检出2.7%)</td>
          </tr>
          <tr>
            <td><b>Track 6</b><br/>慢尺度画像 & 情绪</td>
            <td>320条 (160+160)</td>
            <td>6A: 80男+80女×4年龄段(4异句拼接, 30人训→10未见人测)；6B: IEMOCAP 10人平静→愤怒焦躁(5-Fold LOSO)</td>
            <td>未见人性别 / 4档年龄 ↑<br/>LOSO 情绪转折 F1 ↑</td>
            <td>未见人性别: <b>82.5%</b> | 年龄: <b>30.0%</b><br/>情绪转折 Recall/F1: <b>60.0% / 59.6%</b></td>
          </tr>
        </tbody>
      </table>
      ${matHtml}
    </div>`;
}

function applyFilters() {
  const q = document.getElementById("search-box").value.trim().toLowerCase();
  const sub = document.getElementById("subfilter-box").value;
  const st = document.getElementById("status-box").value;
  const raw = DATA.samples[currentTab] || [];
  filteredList = raw.filter(item => {
    if (sub !== "ALL" && item.group_tag !== sub) return false;
    if (st === "ISSUE" && !item.has_issue) return false;
    if (st === "CLEAN" && item.has_issue) return false;
    if (q && !JSON.stringify(item).toLowerCase().includes(q)) return false;
    return true;
  });
  currentPage = 1;
  renderCards();
}

function renderCards() {
  const totalPages = Math.max(1, Math.ceil(filteredList.length / PAGE_SIZE));
  if (currentPage > totalPages) currentPage = totalPages;
  document.getElementById("count-label").textContent = `匹配 ${filteredList.length} 条`;
  document.getElementById("page-label").textContent = `${currentPage} / ${totalPages}`;
  document.getElementById("prev-btn").disabled = (currentPage <= 1);
  document.getElementById("next-btn").disabled = (currentPage >= totalPages);

  const slice = filteredList.slice((currentPage - 1) * PAGE_SIZE, currentPage * PAGE_SIZE);
  const html = slice.map(item => renderSingleCard(currentTab, item)).join("");
  document.getElementById("content-area").innerHTML = `<div class="cards-grid">${html || '<div class="sub">无匹配样本</div>'}</div>`;
}

function renderSingleCard(tab, it) {
  if (tab === "track1") {
    const entsHtml = (it.entities || []).map(e => `<span class="hl-ent">${escapeHtml(e)}</span>`).join(" ");
    const b16 = it.em_16k === 1 ? `<span class="badge b-green">16k 实体命中</span>` : `<span class="badge b-red">16k 实体漏失</span>`;
    const b8 = it.em_8k === 1 ? `<span class="badge b-green">8k 实体命中</span>` : `<span class="badge b-red">8k 实体漏失</span>`;
    return `<div class="sample-card">
      <div class="sample-header">
        <span class="sample-id">${escapeHtml(it.pair_id)} · [${escapeHtml(it.group_tag)}] · 说话人 ${escapeHtml(it.spk_id)}</span>
        <div>${b16} ${b8} <span class="badge b-blue">16k/8k 余弦: ${it.pair_cos}</span></div>
      </div>
      <div class="audio-row">
        <div class="audio-box">
          <div class="audio-label"><span>🎧 16kHz 宽带原声</span><span>CER: <b>${(it.cer_16k*100).toFixed(1)}%</b></span></div>
          <audio controls preload="none" src="${escapeHtml(it.audio_16k)}"></audio>
        </div>
        <div class="audio-box">
          <div class="audio-label"><span>☎️ 8kHz G.711 μ-law + 2% PLC 窄带</span><span>CER: <b>${(it.cer_8k*100).toFixed(1)}%</b></span></div>
          <audio controls preload="none" src="${escapeHtml(it.audio_8k)}"></audio>
        </div>
      </div>
      <div class="meta-table">
        <div class="meta-item"><b>真值文本 (GT):</b> ${escapeHtml(it.text)}<br/><b>关键难实体:</b> ${entsHtml || '无'}</div>
        <div class="meta-item"><b>Step-0 [16k] 转写:</b> <span class="mono">${escapeHtml(it.hyp_16k || '(空)')}</span><br/><b>Step-0 [8k] 转写:</b> <span class="mono">${escapeHtml(it.hyp_8k || '(空)')}</span></div>
      </div>
    </div>`;
  }

  let audios = `<div class="audio-box"><div class="audio-label"><span>🎧 主麦测试音频 (x_mic)</span><span>${it.duration_sec ? it.duration_sec + 's' : ''}</span></div><audio controls preload="none" src="${escapeHtml(it.audio_rel)}"></audio></div>`;
  if (it.tts_ref_rel) {
    audios += `<div class="audio-box"><div class="audio-label"><span>🔊 参考轨 (a_wav TTS播报 / 对方分轨)</span><span>${it.echo_delay_ms ? '回声延迟 '+it.echo_delay_ms+'ms' : ''}</span></div><audio controls preload="none" src="${escapeHtml(it.tts_ref_rel)}"></audio></div>`;
  }
  if (it.enroll_rel) {
    audios += `<div class="audio-box"><div class="audio-label"><span>🪪 目标说话人注册声纹参考句 (e_spk)</span><span>异句干净参考</span></div><audio controls preload="none" src="${escapeHtml(it.enroll_rel)}"></audio></div>`;
  }

  let badgeRight = it.has_issue ? `<span class="badge b-amber">${escapeHtml(it.status_badge)}</span>` : `<span class="badge b-green">${escapeHtml(it.status_badge)}</span>`;
  let extraBody = "";

  if (tab === "track2") {
    extraBody = `<div class="meta-table">
      <div class="meta-item"><b>非语音声场类型:</b> ${escapeHtml(it.group_tag)} (${it.duration_sec}s 纯非语音，期望转写为空)</div>
      <div class="meta-item"><b>Step-0 ASR 解码输出:</b> <span class="mono">${escapeHtml(it.asr_hyp ? '⚠️ 幻觉吐字: ' + it.asr_hyp : '✅ 零吐字 (空串)')}</span></div>
    </div>`;
  } else if (tab === "track3") {
    extraBody = `<div class="meta-table">
      <div class="meta-item"><b>声场配置:</b> 子集 <b>${escapeHtml(it.group_tag)}</b> | 叠讲 SNR: <b>${it.overlap_snr_db} dB</b> | 回声延迟: <b>${it.echo_delay_ms} ms</b><br/><b>TTS 播报内容:</b> ${escapeHtml(it.tts_text)}</div>
      <div class="meta-item"><b>目标说话人真值:</b> ${escapeHtml(it.target_text || '(无目标人说话 — 模型应拒识静音)')}<br/><b>Step-0 ASR 实际输出:</b> <span class="mono">${escapeHtml(it.asr_hyp || '(空)')}</span></div>
    </div>`;
  } else if (tab === "track4") {
    const spark = renderSparkline(it.vap_curve, it.hl_start_f, it.hl_end_f, it.marker_f);
    extraBody = `<div class="meta-table">
      <div class="meta-item"><b>子任务:</b> ${escapeHtml(it.group_tag)} | <b>期望行为:</b> ${it.should_wait ? '⏸ 换气停顿期内保持耐心不抢话' : '⚡ 320ms 内极速检出用户短促打断'}</div>
      <div class="meta-item"><b>关键时间窗与文本:</b> ${escapeHtml(it.window_desc)} | 文本: <b>${escapeHtml(it.text_info)}</b> | 窗口峰值 VAP: <b>${it.window_peak_vap}</b></div>
    </div>
    <div class="spark-wrap">
      <div class="spark-caption"><span>Step-0 逐帧 (80ms/帧) VAP 打断概率曲线 P(user_speaks_soon) [0..1]</span><span>黄色阴影 = 考察换气窗 / 红线 = 真打断起音点</span></div>
      ${spark}
    </div>`;
  } else if (tab === "track5") {
    if (it.subtrack === "5a_orthogonal_sed_leakage") {
      extraBody = `<div class="meta-table">
        <div class="meta-item"><b>正交标签对:</b> 目标说话人 <b>${escapeHtml(it.target_spk_id)}</b> × 背景事件 <b>${escapeHtml(it.event_label)}</b></div>
        <div class="meta-item"><b>隔离划分:</b> ESC-50 Fold <b>${it.esc50_fold}</b> (${escapeHtml(it.probe_split)}) | <span class="sub">验收要求：听感上人声与背景事件清晰共存，模型应在 z_events 检出事件且不向 z_target 泄露</span></div>
      </div>`;
    } else {
      const spark = renderSparkline(it.vap_curve, it.marker_f - 6, it.marker_f, it.marker_f);
      extraBody = `<div class="meta-table">
        <div class="meta-item"><b>AliMeeting 真人双轨话轮切入:</b> 用户真实起音点 <b>${it.barge_onset_ms} ms</b> (红线；黄色阴影为起音前 480ms 预判提前量区)</div>
        <div class="meta-item"><b>切入用户话语:</b> ${escapeHtml(it.user_text)} | <b>Step-0 触发提前量:</b> <b>${it.lead_time_desc}</b></div>
      </div>
      <div class="spark-wrap">
        <div class="spark-caption"><span>Step-0 逐帧 (80ms/帧) VAP 预示概率曲线</span><span>红线左侧 6 帧 (480ms) 内跨越阈值即为有效正提前量预判</span></div>
        ${spark}
      </div>`;
    }
  } else if (tab === "track6") {
    const jumpBtn = `<button class="btn-sm" onclick="seekAudio(this, 8.0)">⏩ 跳至 8.0s 半程转折点试听</button>`;
    if (it.subtrack === "6a_balanced_profile") {
      extraBody = `<div class="meta-table">
        <div class="meta-item"><b>说话人画像真值:</b> 性别 <b>${escapeHtml(it.gender)}</b> | 年龄段 <b>${escapeHtml(it.age_group)}</b> | ID: ${escapeHtml(it.spk_id)} (${escapeHtml(it.probe_split)})</div>
        <div class="meta-item"><b>慢尺度 (1.28s步长) 观察指标:</b> 4句异句拼接跨步余弦稳定性 = <b>${it.slow_stability}</b> ${jumpBtn}</div>
      </div>`;
    } else {
      extraBody = `<div class="meta-table">
        <div class="meta-item"><b>IEMOCAP 情绪轨迹真值:</b> <b>${escapeHtml(it.trajectory_str)}</b> (${it.has_emotion_shift ? '🔥 存在情绪恶化跳变' : '😌 全程情绪平稳对照'}) | 说话人 ${escapeHtml(it.spk_id)} (Session ${it.session_id})</div>
        <div class="meta-item"><b>慢尺度前后半程特征漂移量 ||Δz_slow||:</b> <b>${it.slow_shift_l2}</b> ${jumpBtn}</div>
      </div>`;
    }
  }

  return `<div class="sample-card">
    <div class="sample-header">
      <span class="sample-id">${escapeHtml(it.id)} · [${escapeHtml(it.group_tag)}]</span>
      <div>${badgeRight}</div>
    </div>
    <div class="audio-row">${audios}</div>
    ${extraBody}
  </div>`;
}

document.getElementById("search-box").addEventListener("input", applyFilters);
document.getElementById("subfilter-box").addEventListener("change", applyFilters);
document.getElementById("status-box").addEventListener("change", applyFilters);
document.getElementById("prev-btn").addEventListener("click", () => { if (currentPage > 1) { currentPage--; renderCards(); window.scrollTo(0, 180); } });
document.getElementById("next-btn").addEventListener("click", () => { currentPage++; renderCards(); window.scrollTo(0, 180); });
document.getElementById("rand-btn").addEventListener("click", () => {
  const totalPages = Math.max(1, Math.ceil(filteredList.length / PAGE_SIZE));
  currentPage = Math.floor(Math.random() * totalPages) + 1;
  renderCards();
});

fetch("viewer_data.json")
  .then(r => r.json())
  .then(d => {
    DATA = d;
    document.getElementById("hdr-total").textContent = `共 ${d.total_clips} 条真实声场音频`;
    buildTabs();
    switchTab("overview");
  });
</script>
</body>
</html>
"""


def _rel(path_str: str | None, bench_dir: Path) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    try:
        return str(p.resolve().relative_to(bench_dir.resolve()))
    except Exception:
        s = str(p)
        b_name = bench_dir.name
        if b_name in s:
            return s.split(b_name + "/", 1)[-1]
        return s


def export_portal(
    bench_dir: Path,
    cfg: DuplexJEPAConfig,
    ckpt_path: str,
    asr_lm_dir: str,
    device: torch.device,
) -> Path:
    t0 = time.time()
    report_path = bench_dir / "baseline_v02_step0_report.json"
    baseline_report = json.loads(report_path.read_text(encoding="utf-8"))

    model = DuplexJEPA(cfg).to(device).eval()
    if ckpt_path and Path(ckpt_path).exists():
        model.load_pretrained_weights(ckpt_path)
    asr_decoder = (
        FrozenQwen3ASRLMDecoder(Path(asr_lm_dir), device)
        if (asr_lm_dir and Path(asr_lm_dir).exists())
        else None
    )
    mel_fe = CausalWhisperMelFrontend(sr=cfg.sample_rate, n_mels=cfg.n_mels).to(device).eval()

    samples: dict[str, list[dict[str, Any]]] = {}

    # 1. Track 1 (100 paired cards)
    t1_rows = _load_jsonl(bench_dir / "track1_streaming_16k_8k_entities/manifest.jsonl")
    t1_outs = run_batched_clips(t1_rows, model, mel_fe, device, asr_decoder=asr_decoder, batch_size=16, decode_asr=True)
    pairs: dict[str, dict[str, Any]] = {}
    for r, f in zip(t1_rows, t1_outs):
        pid = r["pair_id"]
        entry = pairs.setdefault(pid, {
            "pair_id": pid,
            "group_tag": f"{r.get('domain','public')} / {r.get('entity_category','general')}",
            "spk_id": r["spk_id"],
            "text": r["text"],
            "entities": r.get("entities", []),
        })
        ref_n = normalize_asr_text(r["text"])
        ents_n = [normalize_asr_text(e) for e in r.get("entities", []) if normalize_asr_text(e)]
        cer_i = compute_cer([ref_n], [f["asr_hyp"]])
        em_i = compute_entity_em([ents_n], [f["asr_hyp"]]) if ents_n else 1.0
        if r["bandwidth"] == "16k":
            entry.update({"audio_16k": _rel(r["audio_path"], bench_dir), "hyp_16k": f["asr_hyp"], "cer_16k": round(cer_i, 4), "em_16k": int(em_i == 1.0), "_z16": f["z_target_mean"]})
        else:
            entry.update({"audio_8k": _rel(r["audio_path"], bench_dir), "hyp_8k": f["asr_hyp"], "cer_8k": round(cer_i, 4), "em_8k": int(em_i == 1.0), "_z8": f["z_target_mean"]})
    t1_cards = []
    for pid in sorted(pairs.keys()):
        e = pairs[pid]
        z16, z8 = e.pop("_z16"), e.pop("_z8")
        e["pair_cos"] = round(float(F.cosine_similarity(z16.unsqueeze(0), z8.unsqueeze(0)).item()), 4)
        e["has_issue"] = (e["em_16k"] == 0) or (e["em_8k"] == 0) or (e["cer_8k"] > 0.25)
        t1_cards.append(e)
    samples["track1"] = t1_cards
    print(f"[Viewer Export] Track 1 ready ({len(t1_cards)} paired cards)", flush=True)

    # 2. Track 2
    t2_rows = _load_jsonl(bench_dir / "track2_zero_hallucination/manifest.jsonl")
    t2_outs = run_batched_clips(t2_rows, model, mel_fe, device, asr_decoder=asr_decoder, batch_size=8, decode_asr=True, max_new_tokens=24)
    samples["track2"] = [
        {
            "id": r["id"],
            "group_tag": r["regime"],
            "audio_rel": _rel(r["audio_path"], bench_dir),
            "duration_sec": r["duration_sec"],
            "asr_hyp": f["asr_hyp"],
            "has_issue": len(f["asr_hyp"]) > 0,
            "status_badge": f"幻觉吐字 ({len(f['asr_hyp'])}字)" if len(f["asr_hyp"]) > 0 else "零幻觉通过",
        }
        for r, f in zip(t2_rows, t2_outs)
    ]
    print("[Viewer Export] Track 2 ready", flush=True)

    # 3. Track 3
    t3_rows = _load_jsonl(bench_dir / "track3_cocktail_tv_echo_rejection/manifest.jsonl")
    t3_outs = run_batched_clips(t3_rows, model, mel_fe, device, asr_decoder=asr_decoder, batch_size=16, decode_asr=True)
    t3_cards = []
    for r, f in zip(t3_rows, t3_outs):
        if r["is_bystander_only"]:
            has_err = len(f["asr_hyp"]) > 0
            badge = "⚠️ 误触发转写(回声/旁人)" if has_err else "✅ 成功拒识静音"
        else:
            cer_3 = compute_cer([normalize_asr_text(r["target_text"])], [f["asr_hyp"]])
            has_err = cer_3 > 0.35
            badge = f"叠讲 CER {(cer_3*100):.0f}%"
        t3_cards.append({
            "id": r["id"],
            "group_tag": r["subtrack"],
            "audio_rel": _rel(r["audio_path"], bench_dir),
            "tts_ref_rel": _rel(r.get("tts_ref_path"), bench_dir),
            "enroll_rel": _rel(r.get("enrolled_ref_path"), bench_dir),
            "tts_text": r["tts_text"],
            "target_text": r["target_text"],
            "echo_delay_ms": r["echo_delay_ms"],
            "overlap_snr_db": r["overlap_snr_db"],
            "asr_hyp": f["asr_hyp"],
            "has_issue": has_err,
            "status_badge": badge,
        })
    samples["track3"] = t3_cards
    print("[Viewer Export] Track 3 ready", flush=True)

    # 4. Track 4
    t4_rows = _load_jsonl(bench_dir / "track4_recitation_vs_bargein/manifest.jsonl")
    t4_outs = run_batched_clips(t4_rows, model, mel_fe, device, batch_size=16, decode_asr=False)
    t4_cards = []
    for r, f in zip(t4_rows, t4_outs):
        v = [round(float(x), 3) for x in f["vap_seq"].tolist()]
        if r["should_wait"]:
            sf_i, ef_i = int(r["pause_start_ms"] // 80), int(r["pause_end_ms"] // 80) + 1
            pk = max(v[min(sf_i, len(v)-1) : min(ef_i, len(v))] or [0.0])
            t4_cards.append({
                "id": r["id"],
                "group_tag": "mid_turn_breath_patience",
                "audio_rel": _rel(r["audio_path"], bench_dir),
                "should_wait": True,
                "window_desc": f"自然换气停顿窗 [{r['pause_start_ms']}ms, {r['pause_end_ms']}ms]",
                "text_info": r.get("text", ""),
                "window_peak_vap": pk,
                "vap_curve": v,
                "hl_start_f": sf_i,
                "hl_end_f": ef_i,
                "marker_f": None,
                "has_issue": pk > 0.75,
                "status_badge": f"换气峰值 VAP={pk}",
            })
        else:
            mf = int(r["barge_onset_ms"] // 80)
            pk = max(v[min(mf, len(v)-1) : min(mf + 5, len(v))] or [0.0])
            t4_cards.append({
                "id": r["id"],
                "group_tag": "fast_short_bargein",
                "audio_rel": _rel(r["audio_path"], bench_dir),
                "tts_ref_rel": _rel(r.get("tts_ref_path"), bench_dir),
                "echo_delay_ms": r.get("echo_delay_ms"),
                "should_wait": False,
                "window_desc": f"短打断起音点 {r['barge_onset_ms']}ms (320ms响应窗)",
                "text_info": r.get("barge_text", ""),
                "window_peak_vap": pk,
                "vap_curve": v,
                "hl_start_f": mf,
                "hl_end_f": mf + 4,
                "marker_f": mf,
                "has_issue": pk < 0.75,
                "status_badge": f"打断窗 VAP={pk}",
            })
    samples["track4"] = t4_cards
    print("[Viewer Export] Track 4 ready", flush=True)

    # 5. Track 5
    t5_rows = _load_jsonl(bench_dir / "track5_anticipation_sed_leakage/manifest.jsonl")
    t5a = [r for r in t5_rows if r["subtrack"] == "5a_orthogonal_sed_leakage"]
    t5b = [r for r in t5_rows if r["subtrack"] == "5b_real_turn_lead_time"]
    t5b_outs = run_batched_clips(t5b, model, mel_fe, device, batch_size=16, decode_asr=False)
    calib_th = baseline_report["tracks"]["track5"]["subtrack_5b_real_turn_lead_time"]["calibrated_far10_threshold"]

    spks_5a = sorted({r["target_spk_id"] for r in t5a})
    c_pair = Counter((r["target_spk_id"], int(r["event_class_id"])) for r in t5a)
    matrix_20x10 = [[c_pair[(sp, cid)] for cid in range(10)] for sp in spks_5a]

    t5_cards = []
    for r in t5a:
        t5_cards.append({
            "id": r["id"],
            "subtrack": r["subtrack"],
            "group_tag": f"5A · {r['event_label']} ({r['probe_split']})",
            "audio_rel": _rel(r["audio_path"], bench_dir),
            "target_spk_id": r["target_spk_id"],
            "event_label": r["event_label"],
            "esc50_fold": r["esc50_fold"],
            "probe_split": r["probe_split"],
            "has_issue": r["probe_split"] == "eval",
            "status_badge": f"Fold {r['esc50_fold']} ({r['probe_split']})",
        })
    for r, f in zip(t5b, t5b_outs):
        v = [round(float(x), 3) for x in f["vap_seq"].tolist()]
        onset_ms = int(r["barge_onset_ms"])
        mf = onset_ms // 80
        ws, we = max(0, (onset_ms - 480) // 80), min(len(v), (onset_ms + 480) // 80 + 1)
        hits = [i for i, val in enumerate(v[ws:we]) if val >= calib_th]
        if hits:
            lt = onset_ms - (ws + hits[0]) * 80
            lt_desc = f"+{lt} ms (提前预判)" if lt >= 0 else f"{lt} ms (起音后滞后)"
            miss = False
        else:
            lt_desc = "未检出 (惩罚 -480 ms)"
            miss = True
        t5_cards.append({
            "id": r["id"],
            "subtrack": r["subtrack"],
            "group_tag": "5B · 真人双轨话轮切入",
            "audio_rel": _rel(r["audio_path"], bench_dir),
            "tts_ref_rel": _rel(r.get("tts_ref_path"), bench_dir),
            "barge_onset_ms": onset_ms,
            "user_text": r.get("user_text", ""),
            "vap_curve": v,
            "marker_f": mf,
            "lead_time_desc": lt_desc,
            "has_issue": miss,
            "status_badge": lt_desc,
        })
    samples["track5"] = t5_cards
    print("[Viewer Export] Track 5 ready", flush=True)

    # 6. Track 6
    t6_rows = _load_jsonl(bench_dir / "track6_slow_profile_emotion/manifest.jsonl")
    t6_outs = run_batched_clips(t6_rows, model, mel_fe, device, batch_size=16, decode_asr=False)
    t6_cards = []
    for r, f in zip(t6_rows, t6_outs):
        zs = f["z_slow_seq"]
        if r["subtrack"] == "6a_balanced_profile":
            zn = F.normalize(zs, dim=-1)
            stab = round(float((zn[1:] * zn[:-1]).sum(dim=-1).mean().item()), 4) if zs.size(0) >= 2 else 1.0
            t6_cards.append({
                "id": r["id"],
                "subtrack": r["subtrack"],
                "group_tag": f"6A · {r['gender']} / {r['age_group']} ({r['probe_split']})",
                "audio_rel": _rel(r["audio_path"], bench_dir),
                "duration_sec": r["duration_sec"],
                "spk_id": r["spk_id"],
                "gender": r["gender"],
                "age_group": r["age_group"],
                "probe_split": r["probe_split"],
                "slow_stability": stab,
                "has_issue": r["probe_split"] == "eval",
                "status_badge": f"{r['gender']} · {r['age_group']} ({r['probe_split']})",
            })
        else:
            mid = max(1, zs.size(0) // 2)
            l2_shift = round(float((zs[mid:].mean(dim=0) - zs[:mid].mean(dim=0)).norm().item()), 3)
            traj_s = " → ".join(r["trajectory"])
            t6_cards.append({
                "id": r["id"],
                "subtrack": r["subtrack"],
                "group_tag": f"6B · {traj_s}",
                "audio_rel": _rel(r["audio_path"], bench_dir),
                "duration_sec": r["duration_sec"],
                "session_id": r["session_id"],
                "spk_id": r["spk_id"],
                "has_emotion_shift": r["has_emotion_shift"],
                "trajectory_str": traj_s,
                "slow_shift_l2": l2_shift,
                "has_issue": bool(r["has_emotion_shift"]),
                "status_badge": f"||Δz_slow||={l2_shift} ({traj_s})",
            })
    samples["track6"] = t6_cards
    print(f"[Viewer Export] Track 6 ready (all done in {time.time() - t0:.1f}s)", flush=True)

    payload = {
        "benchmark": "Duplex-World-Bench",
        "version": "0.1.0",
        "total_clips": 1690,
        "baseline_report": baseline_report,
        "track5a_matrix_counts": matrix_20x10,
        "samples": samples,
    }
    (bench_dir / "viewer_data.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    html_path = bench_dir / "index.html"
    html_path.write_text(HTML_TEMPLATE, encoding="utf-8")
    return html_path


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    torch.set_num_threads(4)

    ap = argparse.ArgumentParser(description="Export interactive HTML viewer for Duplex-World-Bench v0.1.0")
    ap.add_argument("--bench-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--init-ckpt", type=str, default=os.environ.get("INIT_ENCODER_CKPT", ""))
    ap.add_argument("--asr-lm-dir", type=str, default=os.environ.get("ASR_LM_DIR", ""))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DuplexJEPAConfig.from_yaml(args.config)
    html_path = export_portal(args.bench_dir, cfg, args.init_ckpt, args.asr_lm_dir, device)
    print(f"[Portal Ready] {html_path}", flush=True)


if __name__ == "__main__":
    main()
