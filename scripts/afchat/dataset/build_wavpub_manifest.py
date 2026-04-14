import argparse
import csv
import json
import re
from pathlib import Path


AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}
TEXT_CANDIDATE_KEYS = (
    "transcript",
    "text",
    "sentence",
    "content",
    "caption",
    "subtitle",
    "asr",
)
PATH_CANDIDATE_KEYS = (
    "path",
    "audio",
    "audio_path",
    "audio_file",
    "file",
    "filename",
    "wav",
    "mp3",
    "relative_path",
)
SPEAKER_KEYS = ("speaker", "speaker_id", "spk", "host", "role")

NEG_HIGH = ("愤怒", "生气", "崩溃", "恐惧", "害怕", "panic", "angry", "rage", "scream", "吼")
NEG_LOW = ("难过", "悲伤", "失落", "内疚", "压抑", "无力", "sad", "guilty", "depressed")
POS_HIGH = ("兴奋", "开心", "欢呼", "激动", "大笑", "哈哈", "excited", "happy", "cheer", "laugh")


def parse_args():
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Build ChinesePodcastsDataset (dataset.wav.pub) manifest in AF-chat schema from a downloaded package."
    )
    parser.add_argument(
        "--input-root",
        default=str(repo_root / "data" / "afchat" / "raw_sources" / "wavpub_eval"),
        help="Root directory of downloaded wavpub evaluation/full package.",
    )
    parser.add_argument(
        "--output-manifest",
        default=str(repo_root / "data" / "afchat" / "metadata" / "wavpub_eval_manifest_raw.jsonl"),
        help="Output manifest path (JSONL).",
    )
    parser.add_argument(
        "--audio-prefix",
        default="wavpub_eval",
        help="Prefix used in relative_path to avoid collision with other sources.",
    )
    parser.add_argument("--source-name", default="ChinesePodcastsDataset", help="Value for source_name.")
    parser.add_argument("--license", default="dataset_usage_agreement", help="Value for license.")
    parser.add_argument("--language", default="zh", help="Language tag for manifest rows.")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional limit. 0 means all available rows.",
    )
    parser.add_argument(
        "--index-file",
        default="",
        help="Optional metadata index file (csv/tsv/json/jsonl) to map transcripts/speakers.",
    )
    return parser.parse_args()


def safe_str(value):
    if value is None:
        return ""
    return re.sub(r"\s{2,}", " ", str(value).replace("\n", " ").replace("\r", " ")).strip()


def infer_affect_profile(text):
    t = safe_str(text).lower()
    if any(k.lower() in t for k in NEG_HIGH):
        return "negative_high_arousal"
    if any(k.lower() in t for k in NEG_LOW):
        return "negative_low_arousal"
    if any(k.lower() in t for k in POS_HIGH):
        return "positive_high_arousal"
    return "neutral_or_unknown"


def infer_speech_only(hint_text):
    t = safe_str(hint_text)
    if not t:
        return False
    speech_only_patterns = ("无明显环境音", "没有明显环境音", "只有说话声", "室内安静", "录音室")
    return any(p in t for p in speech_only_patterns)


def list_audio_files(root):
    return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS])


def normalize_lookup_key(path_str):
    s = safe_str(path_str).replace("\\", "/")
    return s.lstrip("./")


def try_load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        # Flatten one level if entries under a top key.
        values = []
        for v in data.values():
            if isinstance(v, list):
                values.extend(v)
        if values:
            return [x for x in values if isinstance(x, dict)]
        return []
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    return []


def try_load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def try_load_delimited(path):
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        for row in reader:
            rows.append({k: safe_str(v) for k, v in row.items()})
    return rows


def load_index_rows(index_path):
    ext = index_path.suffix.lower()
    if ext == ".json":
        return try_load_json(index_path)
    if ext == ".jsonl":
        return try_load_jsonl(index_path)
    if ext in {".csv", ".tsv"}:
        return try_load_delimited(index_path)
    return []


def auto_find_index_files(input_root):
    candidates = []
    for path in input_root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() in {".csv", ".tsv", ".json", ".jsonl"}:
            name = path.name.lower()
            if any(token in name for token in ("meta", "index", "manifest", "transcript", "asr", "label", "caption")):
                candidates.append(path)
    return sorted(candidates)[:20]


def pick_first(row, keys):
    for key in row.keys():
        for target in keys:
            if key.lower() == target:
                value = safe_str(row.get(key))
                if value:
                    return value
    return ""


def build_text_index(index_rows):
    mapping = {}
    for row in index_rows:
        audio_path = pick_first(row, PATH_CANDIDATE_KEYS)
        if not audio_path:
            continue
        transcript = pick_first(row, TEXT_CANDIDATE_KEYS)
        speaker = pick_first(row, SPEAKER_KEYS)
        hint = pick_first(row, ("background", "background_hint", "acoustic", "audio_caption", "scene"))
        key = normalize_lookup_key(audio_path)
        mapping[key] = {"transcript": transcript, "speaker_id": speaker or "unknown", "background_hint": hint}
        mapping[normalize_lookup_key(Path(audio_path).name)] = mapping[key]
    return mapping


def build_manifest_rows(args, input_root, audio_files, text_index):
    rows = []
    for audio_path in audio_files:
        rel = normalize_lookup_key(audio_path.relative_to(input_root).as_posix())
        lookup = text_index.get(rel) or text_index.get(normalize_lookup_key(audio_path.name)) or {}
        transcript = safe_str(lookup.get("transcript")) or "无"
        background_hint = safe_str(lookup.get("background_hint"))
        speaker_id = safe_str(lookup.get("speaker_id")) or "unknown"
        affect_profile = infer_affect_profile(f"{transcript} {background_hint}")

        rows.append(
            {
                "audio_path": str(audio_path),
                "relative_path": f"{args.audio_prefix}/{rel}",
                "source_name": args.source_name,
                "license": args.license,
                "language": args.language,
                "transcript": transcript,
                "emotion_label": "",
                "affect_profile": affect_profile,
                "speech_only": infer_speech_only(background_hint),
                "has_speech": transcript not in ("", "无"),
                "music_dominant": False,
                "background_hint": background_hint,
                "speaker_id": speaker_id,
                "start_sec": None,
                "end_sec": None,
            }
        )
    return rows


def main():
    args = parse_args()
    input_root = Path(args.input_root)
    output_manifest = Path(args.output_manifest)

    if not input_root.exists():
        raise FileNotFoundError(f"Input root not found: {input_root}")

    index_rows = []
    if args.index_file:
        index_path = Path(args.index_file)
        if not index_path.exists():
            raise FileNotFoundError(f"Index file not found: {index_path}")
        index_rows.extend(load_index_rows(index_path))
    else:
        for index_file in auto_find_index_files(input_root):
            index_rows.extend(load_index_rows(index_file))

    text_index = build_text_index(index_rows)
    audio_files = list_audio_files(input_root)
    rows = build_manifest_rows(args, input_root=input_root, audio_files=audio_files, text_index=text_index)

    if args.max_rows > 0:
        rows = rows[: args.max_rows]

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(output_manifest, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"input_root={input_root}")
    print(f"audio_files={len(audio_files)}")
    print(f"index_rows={len(index_rows)}")
    print(f"manifest_rows={len(rows)}")
    print(f"output={output_manifest}")


if __name__ == "__main__":
    main()
