import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


AFCHAT_ROOT = Path(__file__).resolve().parents[1]
if str(AFCHAT_ROOT) not in sys.path:
    sys.path.insert(0, str(AFCHAT_ROOT))

from metadata_contract import safe_string  # noqa: E402


def parse_args():
    repo_root = Path(__file__).resolve().parents[3]
    default_manifest = repo_root / "data" / "afchat" / "metadata" / "chinese_emotional_clip_manifest_template.jsonl"
    default_output_root = repo_root / "data" / "afchat" / "raw_sources" / "chinese_emotional_clips"
    default_output_manifest = repo_root / "data" / "afchat" / "metadata" / "chinese_emotional_cut_manifest.jsonl"

    parser = argparse.ArgumentParser(
        description="Cut long-form Chinese audio into AF-chat-ready clips using ffmpeg and a manifest."
    )
    parser.add_argument("--input-manifest", default=str(default_manifest), help="Input JSONL manifest.")
    parser.add_argument("--output-root", default=str(default_output_root), help="Directory where clips are written.")
    parser.add_argument("--output-manifest", default=str(default_output_manifest), help="Output manifest for cut clips.")
    parser.add_argument("--audio-root", default="", help="Optional root used to resolve relative input audio paths.")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Output sample rate.")
    parser.add_argument("--channels", type=int, default=1, help="Output channel count.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip ffmpeg work when the output clip exists.")
    parser.add_argument(
        "--copy-without-segment",
        action="store_true",
        help="Copy/transcode the whole source when start_sec/end_sec are missing instead of rejecting the row.",
    )
    return parser.parse_args()


def load_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def resolve_input_audio(record, audio_root: Path | None):
    audio_path = safe_string(record.get("audio_path")) or safe_string(record.get("path"))
    if not audio_path:
        return None
    path = Path(audio_path)
    if path.is_absolute():
        return path
    if audio_root:
        return audio_root / path
    return path


def coerce_float(value):
    if value in {None, ""}:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_output_relative_path(record, source_audio: Path):
    relative_path = safe_string(record.get("relative_path"))
    if relative_path:
        return Path(relative_path).with_suffix(".wav")

    source_name = safe_string(record.get("source_name")) or "source"
    clip_stem = source_audio.stem
    start_sec = coerce_float(record.get("start_sec"))
    end_sec = coerce_float(record.get("end_sec"))
    if start_sec is not None and end_sec is not None and end_sec > start_sec:
        clip_stem = f"{clip_stem}_{int(start_sec * 1000):08d}_{int(end_sec * 1000):08d}"
    return Path(source_name) / f"{clip_stem}.wav"


def run_ffmpeg(source_audio: Path, output_audio: Path, start_sec, end_sec, sample_rate, channels):
    output_audio.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-y"]
    if start_sec is not None:
        command.extend(["-ss", f"{start_sec:.3f}"])
    command.extend(["-i", str(source_audio)])
    if start_sec is not None and end_sec is not None and end_sec > start_sec:
        command.extend(["-t", f"{(end_sec - start_sec):.3f}"])
    command.extend(
        [
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-vn",
            str(output_audio),
        ]
    )
    subprocess.run(command, check=True, capture_output=True, text=True)


def process_record(record, output_root: Path, audio_root: Path | None, args):
    source_audio = resolve_input_audio(record, audio_root)
    if source_audio is None:
        return None, "missing_audio_path"
    if not source_audio.exists():
        return None, "source_audio_missing"

    start_sec = coerce_float(record.get("start_sec"))
    end_sec = coerce_float(record.get("end_sec"))
    has_segment = start_sec is not None and end_sec is not None and end_sec > start_sec
    if not has_segment and not args.copy_without_segment:
        return None, "missing_segment_bounds"

    output_relative_path = build_output_relative_path(record, source_audio)
    output_audio = output_root / output_relative_path

    if args.skip_existing and output_audio.exists():
        pass
    else:
        try:
            run_ffmpeg(
                source_audio=source_audio,
                output_audio=output_audio,
                start_sec=start_sec if has_segment else None,
                end_sec=end_sec if has_segment else None,
                sample_rate=args.sample_rate,
                channels=args.channels,
            )
        except FileNotFoundError:
            return None, "ffmpeg_not_found"
        except subprocess.CalledProcessError as exc:
            return None, f"ffmpeg_failed:{exc.stderr[-120:] if exc.stderr else 'unknown'}"

    enriched = dict(record)
    enriched["audio_path"] = str(output_audio)
    enriched["relative_path"] = output_relative_path.as_posix()
    enriched["cutting"] = {
        "source_audio_path": str(source_audio),
        "start_sec": start_sec,
        "end_sec": end_sec,
        "sample_rate": args.sample_rate,
        "channels": args.channels,
    }
    return enriched, ""


def main():
    args = parse_args()
    input_manifest = Path(args.input_manifest)
    output_root = Path(args.output_root)
    output_manifest = Path(args.output_manifest)
    audio_root = Path(args.audio_root) if args.audio_root else None

    output_root.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)

    success_rows = []
    failed_rows = []

    for record in load_jsonl(input_manifest):
        enriched, error_reason = process_record(record, output_root=output_root, audio_root=audio_root, args=args)
        if enriched is not None:
            success_rows.append(enriched)
        else:
            failure = dict(record)
            failure["cutting_error"] = error_reason
            failed_rows.append(failure)

    with open(output_manifest, "w", encoding="utf-8") as handle:
        for row in success_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    if failed_rows:
        failed_manifest = output_manifest.with_name(output_manifest.stem + "_failed.jsonl")
        with open(failed_manifest, "w", encoding="utf-8") as handle:
            for row in failed_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Failed rows: {len(failed_rows)} -> {failed_manifest}")

    print(f"Cut clips: {len(success_rows)}")
    print(f"Output root: {output_root}")
    print(f"Output manifest: {output_manifest}")


if __name__ == "__main__":
    main()
