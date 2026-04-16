import argparse
import json
import random
import subprocess
import sys
import wave
from pathlib import Path


AFCHAT_ROOT = Path(__file__).resolve().parents[1]
if str(AFCHAT_ROOT) not in sys.path:
    sys.path.insert(0, str(AFCHAT_ROOT))

from metadata_contract import chinese_char_ratio, detect_language, safe_string  # noqa: E402


NEGATIVE_HIGH = {"angry", "anger", "fear", "fearful", "panic", "frustrated", "negative_high_arousal"}
NEGATIVE_LOW = {"sad", "sadness", "disappointed", "negative_low_arousal", "guilty"}
POSITIVE_HIGH = {"happy", "joy", "excited", "surprise", "surprised", "playful", "positive_high_arousal"}
NEUTRAL = {"neutral", "calm", "positive_low_arousal", "mixed"}

EMOTION_KEYWORDS = {
    "negative_high_arousal": ("气死", "崩溃", "发火", "吼", "怒", "慌", "害怕", "吓", "受不了"),
    "negative_low_arousal": ("难过", "委屈", "失落", "想哭", "沮丧", "内疚", "压抑"),
    "positive_high_arousal": ("太爽", "笑死", "开心", "兴奋", "激动", "太燃", "哈哈"),
}


def parse_args():
    repo_root = Path(__file__).resolve().parents[3]
    default_manifest = repo_root / "data" / "afchat" / "metadata" / "chinese_emotional_clip_manifest_template.jsonl"
    default_output = repo_root / "data" / "afchat" / "metadata" / "chinese_emotional_prefiltered_manifest.jsonl"
    default_rejected = repo_root / "data" / "afchat" / "metadata" / "chinese_emotional_prefiltered_rejected.jsonl"

    parser = argparse.ArgumentParser(
        description="Coarsely prefilter Chinese emotional audio candidates before caption generation."
    )
    parser.add_argument("--input-manifest", default=str(default_manifest), help="Input JSONL manifest.")
    parser.add_argument("--output-manifest", default=str(default_output), help="Accepted output JSONL manifest.")
    parser.add_argument("--rejected-manifest", default=str(default_rejected), help="Rejected output JSONL manifest.")
    parser.add_argument("--audio-root", default="", help="Optional root used to resolve relative audio paths.")
    parser.add_argument("--min-duration", type=float, default=5.0, help="Minimum accepted clip duration in seconds.")
    parser.add_argument("--max-duration", type=float, default=30.0, help="Maximum accepted clip duration in seconds.")
    parser.add_argument(
        "--min-transcript-zh-ratio",
        type=float,
        default=0.15,
        help="Reject clips whose transcript has less Chinese content than this ratio when a transcript exists.",
    )
    parser.add_argument(
        "--allow-missing-transcript",
        action="store_true",
        help="Keep clips even when transcript is missing, as long as the rest of the manifest looks valid.",
    )
    parser.add_argument(
        "--allow-music-dominant",
        action="store_true",
        help="Keep clips flagged as music-dominant instead of rejecting them.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed used for stable tiebreak ordering.")
    return parser.parse_args()


def coerce_bool(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = safe_string(value).lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    return None


def coerce_float(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def resolve_audio_path(record, audio_root: Path | None):
    raw_path = safe_string(record.get("audio_path"))
    if not raw_path:
        raw_path = safe_string(record.get("path"))
    if not raw_path:
        return None

    path = Path(raw_path)
    if path.is_absolute():
        return path
    if audio_root:
        return audio_root / path
    return path


def probe_duration_seconds(audio_path: Path):
    if not audio_path or not audio_path.exists():
        return None

    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as handle:
                return handle.getnframes() / float(handle.getframerate())
        except wave.Error:
            pass

    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        return float(result.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        return None


def get_effective_duration(record, audio_path: Path | None):
    start_sec = coerce_float(record.get("start_sec"))
    end_sec = coerce_float(record.get("end_sec"))
    if start_sec is not None and end_sec is not None and end_sec > start_sec:
        return end_sec - start_sec
    return probe_duration_seconds(audio_path)


def classify_affect_bucket(record):
    affect_profile = safe_string(record.get("affect_profile")).lower()
    emotion_label = safe_string(record.get("emotion_label")).lower()
    transcript = safe_string(record.get("transcript"))
    label = affect_profile or emotion_label

    if label in NEGATIVE_HIGH:
        return "negative_high_arousal"
    if label in NEGATIVE_LOW:
        return "negative_low_arousal"
    if label in POSITIVE_HIGH:
        return "positive_high_arousal"
    if label in NEUTRAL:
        return "neutral_or_calm"

    for bucket, keywords in EMOTION_KEYWORDS.items():
        if any(keyword in transcript for keyword in keywords):
            return bucket

    return "unknown"


def classify_clip_style(record):
    speech_only = coerce_bool(record.get("speech_only"))
    background_hint = safe_string(record.get("background_hint"))
    if speech_only is True:
        return "speech_only"
    if background_hint:
        return "speech_with_scene"
    return "mixed_or_unknown"


def compute_priority(record, affect_bucket, clip_style):
    source_name = safe_string(record.get("source_name"))
    score = 0
    if affect_bucket != "unknown":
        score += 2
    if clip_style == "speech_with_scene":
        score += 1
    if source_name in {"EmotionTalk", "CSEMOTIONS", "ChinesePodcastsDataset"}:
        score += 1
    if safe_string(record.get("transcript")):
        score += 1
    if score >= 4:
        return "high"
    if score >= 2:
        return "medium"
    return "low"


def evaluate_record(record, args, audio_root: Path | None):
    reasons = []
    audio_path = resolve_audio_path(record, audio_root)
    effective_duration = get_effective_duration(record, audio_path)

    transcript = safe_string(record.get("transcript"))
    transcript_zh_ratio = chinese_char_ratio(transcript) if transcript else 0.0
    transcript_language = safe_string(record.get("language")) or detect_language(transcript)
    has_speech = coerce_bool(record.get("has_speech"))
    music_dominant = coerce_bool(record.get("music_dominant"))
    affect_bucket = classify_affect_bucket(record)
    clip_style = classify_clip_style(record)

    if audio_path is None:
        reasons.append("missing_audio_path")
    elif not audio_path.exists() and effective_duration is None:
        reasons.append("audio_missing_and_duration_unknown")

    if effective_duration is None:
        reasons.append("duration_unknown")
    else:
        if effective_duration < args.min_duration:
            reasons.append("too_short")
        if effective_duration > args.max_duration:
            reasons.append("too_long")

    if has_speech is False:
        reasons.append("has_speech_false")

    if music_dominant is True and not args.allow_music_dominant:
        reasons.append("music_dominant")

    if transcript:
        if transcript_language not in {"zh", "mixed"} and transcript_zh_ratio < args.min_transcript_zh_ratio:
            reasons.append("non_chinese_transcript")
    elif not args.allow_missing_transcript:
        reasons.append("missing_transcript")

    keep = not reasons
    priority = compute_priority(record, affect_bucket, clip_style)

    enriched = dict(record)
    enriched["prefilter"] = {
        "keep": keep,
        "reasons": reasons,
        "duration_sec": round(effective_duration, 3) if effective_duration is not None else None,
        "transcript_language": transcript_language,
        "transcript_zh_ratio": round(transcript_zh_ratio, 3),
        "clip_style": clip_style,
        "affect_bucket": affect_bucket,
        "priority": priority,
        "resolved_audio_path": str(audio_path) if audio_path else "",
    }
    return enriched


def main():
    args = parse_args()
    random.seed(args.seed)

    input_path = Path(args.input_manifest)
    output_path = Path(args.output_manifest)
    rejected_path = Path(args.rejected_manifest)
    audio_root = Path(args.audio_root) if args.audio_root else None

    accepted = []
    rejected = []

    for record in load_jsonl(input_path):
        enriched = evaluate_record(record, args=args, audio_root=audio_root)
        if enriched["prefilter"]["keep"]:
            accepted.append(enriched)
        else:
            rejected.append(enriched)

    accepted.sort(
        key=lambda row: (
            row["prefilter"]["priority"],
            row["prefilter"]["affect_bucket"],
            row["prefilter"]["clip_style"],
            safe_string(row.get("relative_path")) or safe_string(row.get("audio_path")),
        )
    )
    rejected.sort(key=lambda row: json.dumps(row["prefilter"]["reasons"], ensure_ascii=False))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as handle:
        for row in accepted:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(rejected_path, "w", encoding="utf-8") as handle:
        for row in rejected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Accepted: {len(accepted)}")
    print(f"Rejected: {len(rejected)}")
    print(f"Output manifest: {output_path}")
    print(f"Rejected manifest: {rejected_path}")


if __name__ == "__main__":
    main()
