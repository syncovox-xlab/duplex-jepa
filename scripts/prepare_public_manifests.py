#!/usr/bin/env python3
"""Build standardized JSONL manifests from local public dataset directories/manifests.

All input/output paths are passed via CLI flags (no private paths hardcoded).
Outputs:
  - <out_dir>/speech_train.jsonl
  - <out_dir>/events_train.jsonl
  - <out_dir>/rirs_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg"}


def scan_audio_dir(directory: Path, limit: int = 0) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not directory.exists():
        return rows
    for root, _, files in os.walk(directory):
        for fname in sorted(files):
            if Path(fname).suffix.lower() in AUDIO_EXTS:
                rows.append({"audio_path": str(Path(root) / fname), "source": directory.name})
                if 0 < limit <= len(rows):
                    return rows
    return rows


def import_existing_jsonl(jsonl_path: Path, limit: int = 0) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not jsonl_path.exists():
        return rows
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("is_valid", True) is False:
                    continue
                ap = obj.get("audio_path") or obj.get("wav") or obj.get("path")
                if ap and Path(ap).exists():
                    rows.append({"audio_path": str(ap), "source": jsonl_path.parent.name})
                    if 0 < limit <= len(rows):
                        return rows
            except Exception:
                continue
    return rows


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare public dataset JSONL manifests for Duplex-JEPA")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--speech-jsonl", type=Path, action="append", default=[])
    ap.add_argument("--speech-dir", type=Path, action="append", default=[])
    ap.add_argument("--event-dir", type=Path, action="append", default=[])
    ap.add_argument("--rir-dir", type=Path, action="append", default=[])
    ap.add_argument("--max-per-source", type=int, default=50000)
    args = ap.parse_args()

    speech_rows: list[dict[str, str]] = []
    for jp in args.speech_jsonl:
        speech_rows.extend(import_existing_jsonl(jp, limit=args.max_per_source))
    for dp in args.speech_dir:
        speech_rows.extend(scan_audio_dir(dp, limit=args.max_per_source))

    event_rows: list[dict[str, str]] = []
    for dp in args.event_dir:
        event_rows.extend(scan_audio_dir(dp, limit=args.max_per_source))

    rir_rows: list[dict[str, str]] = []
    for dp in args.rir_dir:
        rir_rows.extend(scan_audio_dir(dp, limit=args.max_per_source))

    write_jsonl(args.out_dir / "speech_train.jsonl", speech_rows)
    write_jsonl(args.out_dir / "events_train.jsonl", event_rows)
    if rir_rows:
        write_jsonl(args.out_dir / "rirs_train.jsonl", rir_rows)

    summary = {
        "speech_count": len(speech_rows),
        "events_count": len(event_rows),
        "rirs_count": len(rir_rows),
        "out_dir": str(args.out_dir),
    }
    (args.out_dir / "manifest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
