"""
Ensure every item in research_corpora_five_manifest has a WAV path + duration_sec.

- Existing .wav: measure duration in place (no copy). wav_path = audio_path.
- .mp4 (CH-SIMS): ffmpeg → PCM16 mono 16kHz WAV under research_corpora_wav_export/.

Outputs:
  data/afchat/metadata/research_corpora_wav_duration.jsonl  (one row per slice + duration)
  data/afchat/metadata/research_corpora_duration_stats.json (per-corpus aggregates)

Usage:
  .venv/bin/python scripts/afchat/dataset/convert_corpus_to_wav_and_duration.py
  .venv/bin/python scripts/afchat/dataset/convert_corpus_to_wav_and_duration.py --max-rows 1000  # smoke test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import soundfile as sf


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def wav_duration_seconds(path: Path) -> float:
    info = sf.info(str(path))
    return float(info.duration)


def safe_name(video_id: str, clip_id: str, audio_path: str) -> str:
    raw = f"{video_id}_{clip_id}"
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in raw)[:160]
    if not safe:
        safe = "clip"
    h = hashlib.md5(audio_path.encode()).hexdigest()[:10]
    return f"{safe}_{h}.wav"


def ffmpeg_mp4_to_wav(mp4: Path, out_wav: Path, sample_rate: int = 16000) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(mp4),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        str(out_wav),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {mp4}: {r.stderr[-2000:]}")


def process_row(args: tuple) -> dict:
    """Worker: (row_dict, mp4_out_root). Returns row with duration + wav_path."""
    row, mp4_out_root = args
    path = Path(row["audio_path"])
    corpus = row.get("corpus_id", "")
    out = dict(row)
    suf = path.suffix.lower()

    try:
        if suf == ".wav":
            out["wav_path"] = str(path.resolve())
            out["duration_sec"] = round(wav_duration_seconds(path), 4)
            out["wav_source"] = "native_wav"
        elif suf in (".mp4", ".mov", ".mkv"):
            name = safe_name(
                str(row.get("video_id", "v")),
                str(row.get("clip_id", "c")),
                row.get("audio_path", ""),
            )
            dest = mp4_out_root / "CH-SIMS-v2_from_mp4" / name
            if not dest.is_file():
                ffmpeg_mp4_to_wav(path, dest)
            out["wav_path"] = str(dest.resolve())
            out["duration_sec"] = round(wav_duration_seconds(dest), 4)
            out["wav_source"] = "ffmpeg_from_video"
        else:
            out["wav_path"] = str(path.resolve())
            out["duration_sec"] = None
            out["wav_source"] = f"unsupported_suffix:{suf}"
            out["error"] = "unsupported audio container"
    except Exception as e:
        out["wav_path"] = None
        out["duration_sec"] = None
        out["error"] = str(e)
        out["wav_source"] = "error"
    return out


def parse_args():
    root = repo_root()
    p = argparse.ArgumentParser()
    p.add_argument(
        "--manifest-in",
        default=str(root / "data" / "afchat" / "metadata" / "research_corpora_five_manifest.jsonl"),
    )
    p.add_argument(
        "--manifest-out",
        default=str(root / "data" / "afchat" / "metadata" / "research_corpora_wav_duration.jsonl"),
    )
    p.add_argument(
        "--stats-out",
        default=str(root / "data" / "afchat" / "metadata" / "research_corpora_duration_stats.json"),
    )
    p.add_argument(
        "--mp4-wav-root",
        default=str(root / "data" / "afchat" / "raw_sources" / "research_corpora_wav_export"),
        help="Where to write WAV files converted from MP4.",
    )
    p.add_argument("--max-rows", type=int, default=0, help="0 = all rows (smoke test if set).")
    p.add_argument("--ffmpeg-workers", type=int, default=4, help="Parallel ffmpeg jobs for video.")
    p.add_argument("--wav-workers", type=int, default=8, help="Thread pool for WAV duration scans.")
    return p.parse_args()


def main():
    args = parse_args()
    manifest_in = Path(args.manifest_in)
    if not manifest_in.is_file():
        print(f"Missing manifest: {manifest_in}", file=sys.stderr)
        sys.exit(1)

    mp4_root = Path(args.mp4_wav_root)
    mp4_root.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(manifest_in, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if args.max_rows > 0:
        rows = rows[: args.max_rows]

    wav_rows = [r for r in rows if str(r.get("audio_path", "")).lower().endswith(".wav")]
    mp4_rows = [r for r in rows if str(r.get("audio_path", "")).lower().endswith((".mp4", ".mov", ".mkv"))]
    other = len(rows) - len(wav_rows) - len(mp4_rows)

    print(
        f"Rows: total={len(rows)} wav={len(wav_rows)} video={len(mp4_rows)} other={other}",
        file=sys.stderr,
    )

    by_index: dict[int, dict] = {}

    # WAV durations (threaded I/O)
    def dur_one(r: dict) -> dict:
        p = Path(r["audio_path"])
        o = dict(r)
        try:
            o["wav_path"] = str(p.resolve())
            o["duration_sec"] = round(wav_duration_seconds(p), 4)
            o["wav_source"] = "native_wav"
        except Exception as e:
            o["wav_path"] = str(p.resolve())
            o["duration_sec"] = None
            o["error"] = str(e)
            o["wav_source"] = "error"
        return o

    wav_indices = [
        i
        for i, r in enumerate(rows)
        if str(r.get("audio_path", "")).lower().endswith(".wav")
    ]
    if wav_indices:
        print(f"Scanning {len(wav_indices)} WAV files for duration...", file=sys.stderr)
        with ThreadPoolExecutor(max_workers=args.wav_workers) as ex:
            futs = {ex.submit(dur_one, rows[i]): i for i in wav_indices}
            for fut in as_completed(futs):
                row_i = futs[fut]
                by_index[row_i] = fut.result()

    mp4_indices = [
        i
        for i, r in enumerate(rows)
        if str(r.get("audio_path", "")).lower().endswith((".mp4", ".mov", ".mkv"))
    ]
    if mp4_indices:
        print(
            f"Converting {len(mp4_indices)} video clips to WAV (workers={args.ffmpeg_workers})...",
            file=sys.stderr,
        )
        work = [(rows[i], mp4_root) for i in mp4_indices]
        if args.ffmpeg_workers <= 1:
            out_mp4 = [process_row(w) for w in work]
        else:
            with ProcessPoolExecutor(max_workers=args.ffmpeg_workers) as ex:
                out_mp4 = list(ex.map(process_row, work))
        for i, row_dict in zip(mp4_indices, out_mp4):
            by_index[i] = row_dict

    for i, r in enumerate(rows):
        p = str(r.get("audio_path", "")).lower()
        if p.endswith(".wav") or p.endswith((".mp4", ".mov", ".mkv")):
            continue
        o = dict(r)
        o["wav_path"] = None
        o["duration_sec"] = None
        o["wav_source"] = "skipped"
        by_index[i] = o

    ordered = [by_index[i] for i in range(len(rows))]

    out_manifest = Path(args.manifest_out)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(out_manifest, "w", encoding="utf-8") as f:
        for row in ordered:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Stats per corpus_id
    from collections import defaultdict

    per: dict[str, list[float]] = defaultdict(list)
    for row in ordered:
        d = row.get("duration_sec")
        if d is None:
            continue
        try:
            per[row.get("corpus_id", "unknown")].append(float(d))
        except (TypeError, ValueError):
            continue

    stats_out = {}
    for cid, arr in per.items():
        arr.sort()
        n = len(arr)
        s = sum(arr)
        stats_out[cid] = {
            "slice_count": n,
            "total_duration_sec": round(s, 2),
            "total_duration_hours": round(s / 3600.0, 4),
            "mean_sec": round(s / n, 4) if n else 0,
            "min_sec": round(arr[0], 4) if n else 0,
            "max_sec": round(arr[-1], 4) if n else 0,
        }

    with_dur = [r for r in ordered if r.get("duration_sec") is not None]
    total_sec = sum(float(r["duration_sec"]) for r in with_dur)
    stats_out["_all"] = {
        "slice_count": len(with_dur),
        "total_duration_sec": round(total_sec, 2),
        "total_duration_hours": round(total_sec / 3600.0, 4),
    }

    summary = {
        "manifest_in": str(manifest_in),
        "manifest_out": str(out_manifest),
        "mp4_wav_root": str(mp4_root),
        "per_corpus": stats_out,
    }
    with open(args.stats_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(stats_out, ensure_ascii=False, indent=2), file=sys.stderr)
    print(f"Wrote {out_manifest} and {args.stats_out}", file=sys.stderr)


if __name__ == "__main__":
    main()
