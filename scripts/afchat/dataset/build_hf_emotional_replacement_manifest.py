import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from datasets import Audio, load_dataset


CSEMOTIONS_SOURCE = "AIDC-AI/CSEMOTIONS"
EMOTIONTALK_SOURCE = "BAAI/Emotiontalk"

CSEMOTIONS_DEFAULT_QUOTAS = {
    "angry": 72,
    "fearful": 72,
    "happy": 72,
    "neutral": 70,
    "playfulness": 70,
    "sad": 72,
    "surprise": 72,
}

AFFECT_PROFILE_MAP = {
    "angry": "negative_high_arousal",
    "fearful": "negative_high_arousal",
    "happy": "positive_high_arousal",
    "playfulness": "positive_high_arousal",
    "surprise": "positive_high_arousal",
    "sad": "negative_low_arousal",
    "neutral": "neutral_or_calm",
}

BACKGROUND_HINT_MAP = {
    "angry": "录音室近讲人声，背景干净，情绪爆发感明显。",
    "fearful": "录音室近讲人声，背景干净，呼吸和紧张感更容易被听见。",
    "happy": "录音室近讲人声，背景干净，语调明亮。",
    "playfulness": "录音室近讲人声，背景干净，语气轻快带玩笑感。",
    "surprise": "录音室近讲人声，背景干净，情绪起伏明显。",
    "sad": "录音室近讲人声，背景干净，语速和力度偏收。",
    "neutral": "录音室近讲人声，背景干净，语气平稳。",
}


def parse_args():
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Build a Chinese emotional-audio replacement manifest from Hugging Face datasets."
    )
    parser.add_argument(
        "--output-root",
        default=str(repo_root / "data" / "afchat" / "raw_sources" / "hf_emotional_replacement"),
        help="Directory used to save downloaded replacement-source audio clips.",
    )
    parser.add_argument(
        "--output-manifest",
        default=str(repo_root / "data" / "afchat" / "metadata" / "hf_emotional_replacement_manifest.jsonl"),
        help="Final manifest path.",
    )
    parser.add_argument(
        "--report-json",
        default=str(repo_root / "data" / "afchat" / "metadata" / "hf_emotional_replacement_report.json"),
        help="Summary report path.",
    )
    parser.add_argument(
        "--emotiontalk-summary-json",
        default=str(repo_root / "data" / "afchat" / "metadata" / "emotiontalk_metadata_summary.json"),
        help="Path for EmotionTalk metadata-only summary.",
    )
    parser.add_argument(
        "--hf-home",
        default=str(repo_root / ".cache" / "huggingface"),
        help="HF_HOME path that already contains the authenticated login state.",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=500,
        help="Number of manifest rows to produce from CSEMOTIONS.",
    )
    parser.add_argument(
        "--emotiontalk-preview-limit",
        type=int,
        default=1000,
        help="How many EmotionTalk metadata rows to scan for a quick summary.",
    )
    return parser.parse_args()


def safe_text(value):
    if value is None:
        return ""
    return re.sub(r"\s{2,}", " ", str(value).replace("\n", " ").replace("\r", " ")).strip()


def manifest_relative_path(speaker, filename):
    return f"csemotions/{safe_text(speaker) or 'unknown'}/{safe_text(filename)}"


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


def choose_csemotions_rows(target_size, output_root: Path):
    quotas = dict(CSEMOTIONS_DEFAULT_QUOTAS)
    manifest_rows = []
    selected_counts = Counter()
    speaker_counts = Counter()

    ds = load_dataset(CSEMOTIONS_SOURCE, split="train", streaming=True).cast_column("audio", Audio(decode=False))

    for example in ds:
        emotion = safe_text(example.get("emotion")).lower()
        speaker = safe_text(example.get("speaker")) or "unknown"
        transcript = safe_text(example.get("text"))
        audio_obj = example.get("audio") or {}
        source_name = safe_text(audio_obj.get("path")) or f"{speaker}_{emotion}_{len(manifest_rows):05d}.wav"

        if quotas.get(emotion, 0) <= 0:
            continue

        output_rel = manifest_relative_path(speaker, source_name)
        output_abs = output_root / output_rel
        write_audio_bytes(output_abs, audio_obj)

        row = {
            "audio_path": str(output_abs),
            "relative_path": output_rel,
            "source_name": "CSEMOTIONS",
            "license": "Apache-2.0",
            "language": "zh",
            "transcript": transcript or "无",
            "emotion_label": emotion,
            "affect_profile": AFFECT_PROFILE_MAP.get(emotion, "neutral_or_unknown"),
            "speech_only": True,
            "has_speech": bool(transcript),
            "music_dominant": False,
            "background_hint": BACKGROUND_HINT_MAP.get(emotion, "录音室近讲人声，背景干净。"),
            "speaker_id": speaker,
            "start_sec": None,
            "end_sec": None,
        }
        manifest_rows.append(row)
        quotas[emotion] = quotas.get(emotion, 0) - 1
        selected_counts[emotion] += 1
        speaker_counts[speaker] += 1

        if len(manifest_rows) >= target_size:
            break

    return manifest_rows, selected_counts, speaker_counts


def summarize_emotiontalk_metadata(preview_limit: int):
    ds = load_dataset(EMOTIONTALK_SOURCE, split="train", streaming=True)
    emotion_counts = Counter()
    speaker_counts = Counter()
    sample_rows = []
    total = 0

    for example in ds:
        meta = example.get("json")
        if not isinstance(meta, dict):
            continue
        total += 1
        emotion = safe_text(meta.get("emotion_result")) or "unknown"
        speaker = safe_text(meta.get("speaker_id")) or "unknown"
        content = safe_text(meta.get("content"))
        file_path = safe_text(meta.get("file_path"))
        source_attr = meta.get("sourceAttr") or {}
        emotion_counts[emotion] += 1
        speaker_counts[speaker] += 1

        if len(sample_rows) < 20:
            sample_rows.append(
                {
                    "file_path": file_path,
                    "speaker_id": speaker,
                    "emotion_result": emotion,
                    "content": content,
                    "style_cap": safe_text(source_attr.get("style_cap")),
                    "emo_cap": safe_text(source_attr.get("emo_cap")),
                    "spe_cap": safe_text(source_attr.get("spe_cap")),
                }
            )

        if total >= preview_limit:
            break

    return {
        "source_name": "EmotionTalk",
        "mode": "metadata_only",
        "scanned_rows": total,
        "emotion_counts": dict(emotion_counts),
        "top_speakers": dict(speaker_counts.most_common(20)),
        "sample_rows": sample_rows,
    }


def main():
    args = parse_args()
    os.environ["HF_HOME"] = args.hf_home
    output_root = Path(args.output_root)
    output_manifest = Path(args.output_manifest)
    report_json = Path(args.report_json)
    emotiontalk_summary_json = Path(args.emotiontalk_summary_json)

    output_root.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    report_json.parent.mkdir(parents=True, exist_ok=True)
    emotiontalk_summary_json.parent.mkdir(parents=True, exist_ok=True)

    manifest_rows, selected_counts, speaker_counts = choose_csemotions_rows(
        target_size=args.target_size,
        output_root=output_root,
    )
    emotiontalk_summary = summarize_emotiontalk_metadata(args.emotiontalk_preview_limit)

    with open(output_manifest, "w", encoding="utf-8") as handle:
        for row in manifest_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(emotiontalk_summary_json, "w", encoding="utf-8") as handle:
        json.dump(emotiontalk_summary, handle, ensure_ascii=False, indent=2)

    report = {
        "manifest_path": str(output_manifest),
        "target_size": args.target_size,
        "actual_size": len(manifest_rows),
        "source_breakdown": {"CSEMOTIONS": len(manifest_rows), "EmotionTalk": 0},
        "emotion_breakdown": dict(selected_counts),
        "top_speakers": dict(speaker_counts.most_common(20)),
        "notes": [
            "real_v2 currently uses CSEMOTIONS audio because EmotionTalk audio archive is large (~14.8GB).",
            "EmotionTalk metadata summary was generated separately without downloading its audio archive.",
        ],
        "emotiontalk_summary_path": str(emotiontalk_summary_json),
    }
    with open(report_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print(f"manifest_rows={len(manifest_rows)}")
    print(f"output_manifest={output_manifest}")
    print(f"report_json={report_json}")
    print(f"emotiontalk_summary_json={emotiontalk_summary_json}")


if __name__ == "__main__":
    main()
