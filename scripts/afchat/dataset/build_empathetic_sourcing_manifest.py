"""
Empathetic sourcing manifest builder (拓源计划执行脚本).

Wave 1 (default): downloads Chinese emotional speech from Hugging Face `AIDC-AI/CSEMOTIONS`
with per-label quotas aligned to E1–E8 proportions in `sourcing_quota_reference.json`.
All clips are studio / near-field → honest `scene_bucket=S1` (see report for S2–S10 gaps).

Requires: `pip install datasets`, network, HF access (public dataset).

Example:
  HF_HOME="$PWD/.cache/huggingface" python scripts/afchat/dataset/build_empathetic_sourcing_manifest.py \\
    --total 3000 --output-root data/afchat/raw_sources/empathetic_sourcing_wave1
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import hf_connectivity

hf_connectivity.configure_hf_hub_early()

from datasets import Audio, load_dataset

from sourcing_quota import (
    EMOTION_PRIMARY_BY_CSE_SLOT,
    csemotions_label_targets,
    default_repo_quota_path,
    joint_emotion_scene_targets,
    load_quota_reference,
    scene_targets,
)

CSEMOTIONS_SOURCE = "AIDC-AI/CSEMOTIONS"


def parse_args():
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Build empathetic sourcing manifest (Wave 1: CSEMOTIONS, studio=S1)."
    )
    parser.add_argument(
        "--total",
        type=int,
        default=3000,
        help="Total clips to collect (default 3000 pilot).",
    )
    parser.add_argument(
        "--quota-file",
        default=str(default_repo_quota_path()),
        help="Path to sourcing_quota_reference.json.",
    )
    parser.add_argument(
        "--output-root",
        default=str(repo_root / "data" / "afchat" / "raw_sources" / "empathetic_sourcing_wave1"),
        help="Directory to store downloaded wav bytes.",
    )
    parser.add_argument(
        "--output-manifest",
        default=str(repo_root / "data" / "afchat" / "metadata" / "empathetic_sourcing_manifest.jsonl"),
        help="Output JSONL manifest path.",
    )
    parser.add_argument(
        "--report-json",
        default=str(repo_root / "data" / "afchat" / "metadata" / "empathetic_sourcing_report.json"),
        help="Summary report JSON.",
    )
    parser.add_argument(
        "--hf-home",
        default=str(repo_root / ".cache" / "huggingface"),
        help="HF_HOME for caches and auth state.",
    )
    parser.add_argument(
        "--max-passes",
        type=int,
        default=12,
        help="Max streaming passes over the dataset if quotas are not met.",
    )
    parser.add_argument(
        "--resume-from-manifest",
        default="",
        help="Existing JSONL: dedupe by relative_path, skip those paths in the stream, fill remaining slot quotas only.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only write quota math + gap report; do not download audio.",
    )
    return parser.parse_args()


def safe_text(value):
    if value is None:
        return ""
    return re.sub(r"\s{2,}", " ", str(value).replace("\n", " ").replace("\r", " ")).strip()


def manifest_relative_path(subdir: str, speaker: str, filename: str) -> str:
    return f"{subdir}/{safe_text(speaker) or 'unknown'}/{safe_text(filename)}"


def ensure_parent(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def write_audio_bytes(output_path: Path, audio_obj):
    ensure_parent(output_path)
    if output_path.exists():
        return
    audio_bytes = audio_obj.get("bytes")
    if not audio_bytes:
        raise ValueError(f"Missing audio bytes for {output_path.name}")
    with open(output_path, "wb") as handle:
        handle.write(audio_bytes)


BACKGROUND_HINT_MAP = {
    "angry": "录音室近讲人声，背景干净，情绪爆发感明显。",
    "fearful": "录音室近讲人声，背景干净，呼吸和紧张感更容易被听见。",
    "happy": "录音室近讲人声，背景干净，语调明亮。",
    "playfulness": "录音室近讲人声，背景干净，语气轻快带玩笑感。",
    "surprise": "录音室近讲人声，背景干净，情绪起伏明显。",
    "sad": "录音室近讲人声，背景干净，语速和力度偏收。",
    "neutral": "录音室近讲人声，背景干净，语气平稳。",
    "neutral_e1": "录音室近讲人声，背景干净，语气平稳。",
    "neutral_e8": "录音室近讲人声，背景干净，语气偏弱或带疲惫感（由中性样本划分）。",
}

AFFECT_MAP = {
    "angry": "negative_high_arousal",
    "fearful": "negative_high_arousal",
    "happy": "positive_high_arousal",
    "playfulness": "positive_high_arousal",
    "surprise": "positive_high_arousal",
    "sad": "negative_low_arousal",
    "neutral": "neutral_or_calm",
    "neutral_e1": "neutral_or_calm",
    "neutral_e8": "negative_low_arousal",
}


def resolve_cse_slot(emotion_raw: str, remaining: dict[str, int]) -> str | None:
    e = safe_text(emotion_raw).lower()
    if e == "neutral":
        if remaining.get("neutral_e1", 0) > 0:
            return "neutral_e1"
        if remaining.get("neutral_e8", 0) > 0:
            return "neutral_e8"
        return None
    if e in remaining and e in (
        "angry",
        "fearful",
        "happy",
        "playfulness",
        "sad",
        "surprise",
    ):
        return e if remaining[e] > 0 else None
    return None


def fill_csemotions(
    remaining: dict[str, int],
    output_root: Path,
    subdir: str,
    dry_run: bool,
    max_passes: int,
    seen_rel: set[str] | None = None,
):
    manifest_rows: list[dict] = []
    # Use `is not None`: an empty set is a valid "seen" snapshot (must not reset to {}).
    seen: set[str] = set(seen_rel) if seen_rel is not None else set()

    for _pass_idx in range(max_passes):
        if sum(remaining.values()) == 0:
            break
        ds = load_dataset(CSEMOTIONS_SOURCE, split="train", streaming=True).cast_column(
            "audio", Audio(decode=False)
        )
        for example in ds:
            if sum(remaining.values()) == 0:
                break
            emotion_raw = example.get("emotion")
            slot = resolve_cse_slot(str(emotion_raw), remaining)
            if slot is None:
                continue

            speaker = safe_text(example.get("speaker")) or "unknown"
            transcript = safe_text(example.get("text"))
            audio_obj = example.get("audio") or {}
            source_name = safe_text(audio_obj.get("path")) or f"{speaker}_{slot}_{len(manifest_rows):05d}.wav"

            output_rel = manifest_relative_path(subdir, speaker, source_name)
            if output_rel in seen:
                continue
            output_abs = output_root / output_rel

            if not dry_run:
                write_audio_bytes(output_abs, audio_obj)

            primary = EMOTION_PRIMARY_BY_CSE_SLOT[slot]
            row = {
                "audio_path": str(output_abs) if not dry_run else "",
                "relative_path": output_rel,
                "source_name": "CSEMOTIONS",
                "license": "Apache-2.0",
                "language": "zh",
                "transcript": transcript or "无",
                "emotion_label": emotion_raw if isinstance(emotion_raw, str) else str(emotion_raw),
                "affect_profile": AFFECT_MAP.get(slot, "neutral_or_unknown"),
                "speech_only": True,
                "has_speech": bool(transcript),
                "music_dominant": False,
                "background_hint": BACKGROUND_HINT_MAP.get(slot, "录音室近讲人声，背景干净。"),
                "speaker_id": speaker,
                "start_sec": None,
                "end_sec": None,
                "scene_bucket": "S1",
                "emotion_primary": primary,
                "emotion_source": "A",
                "sourcing_wave": "csemotions_studio_s1",
                "csemotions_slot": slot,
            }
            manifest_rows.append(row)
            seen.add(output_rel)
            remaining[slot] -= 1

    return manifest_rows, remaining


def main():
    args = parse_args()
    os.environ["HF_HOME"] = args.hf_home

    quota_path = Path(args.quota_file)
    ref = load_quota_reference(quota_path)
    total = args.total
    if total <= 0:
        print("total must be positive", file=sys.stderr)
        sys.exit(1)

    label_targets = csemotions_label_targets(total)
    joint = joint_emotion_scene_targets(total, ref)
    scene_t = scene_targets(total, ref)

    prior_rows: list[dict] = []
    seen_for_fill: set[str] | None = None
    remaining = dict(label_targets)

    if args.resume_from_manifest.strip():
        resume_path = Path(args.resume_from_manifest)
        if not resume_path.is_file():
            print(f"--resume-from-manifest not found: {resume_path}", file=sys.stderr)
            sys.exit(1)
        unique_by_rel: dict[str, dict] = {}
        with open(resume_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                rel = row.get("relative_path") or ""
                if rel and rel not in unique_by_rel:
                    unique_by_rel[rel] = row
        prior_rows = list(unique_by_rel.values())
        seen_for_fill = set(unique_by_rel.keys())
        slot_counts = Counter()
        for row in prior_rows:
            slot_counts[row["csemotions_slot"]] += 1
        remaining = {k: label_targets[k] - slot_counts.get(k, 0) for k in label_targets}
        for k, v in list(remaining.items()):
            if v < 0:
                print(f"Resume manifest overfills slot {k} by {-v}", file=sys.stderr)
                sys.exit(1)
            if v == 0:
                del remaining[k]

    output_root = Path(args.output_root)
    output_manifest = Path(args.output_manifest)
    report_json = Path(args.report_json)

    output_root.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    report_json.parent.mkdir(parents=True, exist_ok=True)

    subdir = "csemotions"
    new_rows, leftover = fill_csemotions(
        remaining,
        output_root=output_root,
        subdir=subdir,
        dry_run=args.dry_run,
        max_passes=args.max_passes,
        seen_rel=seen_for_fill,
    )
    manifest_rows = prior_rows + new_rows

    # Scene coverage: wave 1 only fills S1
    scene_filled = Counter()
    scene_filled["S1"] = len(manifest_rows)
    scene_gap = {}
    for s, need in scene_t.items():
        have = scene_filled.get(s, 0)
        scene_gap[s] = {"target": need, "have": have, "gap": max(0, need - have)}

    emotion_counts = Counter()
    for row in manifest_rows:
        emotion_counts[row["emotion_primary"]] += 1

    if not args.dry_run:
        with open(output_manifest, "w", encoding="utf-8") as handle:
            for row in manifest_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "total_requested": total,
        "quota_file": str(quota_path),
        "wave": "csemotions_studio_s1",
        "output_root": str(output_root),
        "manifest_path": str(output_manifest),
        "dry_run": args.dry_run,
        "label_targets": label_targets,
        "actual_rows": len(manifest_rows),
        "leftover_slots": {k: v for k, v in leftover.items() if v > 0},
        "emotion_primary_counts": dict(emotion_counts),
        "scene_targets": scene_t,
        "scene_filled_wave1": dict(scene_filled),
        "scene_gap_vs_plan": scene_gap,
        "joint_targets_top": {
            f"{e}|{s}": v for (e, s), v in list(sorted(joint.items(), key=lambda x: -x[1]))[:24]
        },
        "notes": [
            "Wave 1 uses CSEMOTIONS only: studio near-field → scene_bucket S1; emotion_source A.",
            "S2–S10 require additional sources (e.g. EmotionTalk, podcasts, drama — with license).",
            "If leftover_slots non-empty, increase --max-passes or check dataset availability.",
        ],
    }
    with open(report_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nmanifest_rows={len(manifest_rows)} manifest={output_manifest} report={report_json}", file=sys.stderr)


if __name__ == "__main__":
    main()
