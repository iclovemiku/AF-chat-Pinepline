"""
Build a unified JSONL registry for five local research corpora (extracted on disk):

  ESD, M3ED audio, CH-SIMS v2, CSEMOTIONS (Hub parquet → WAV export), EmotionTalk (Audio.tar extracted).

Usage (after running extract_research_corpora.sh):

  .venv/bin/python scripts/afchat/dataset/build_research_corpora_five_manifest.py

Output:
  data/afchat/metadata/research_corpora_five_manifest.jsonl
  (summary printed to stderr only; use research_corpora_duration_stats.json after WAV pass)
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import hf_connectivity

hf_connectivity.configure_hf_hub_early()


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_paths():
    root = repo_root()
    rc = root / "data" / "afchat" / "raw_sources" / "research_corpora"
    return {
        "root": root,
        "research_corpora": rc,
        "esd": rc / "esd",
        "m3ed": rc / "m3ed",
        "emotiontalk": rc / "emotiontalk",
        "ch_sims": rc / "ch_sims_v2",
        "csemotions_export": rc / "csemotions_wav_export",
        "hub_csemotions_data": root
        / "data"
        / "afchat"
        / "raw_sources"
        / "hub_datasets"
        / "AIDC-AI_CSEMOTIONS"
        / "data",
        "out_manifest": root / "data" / "afchat" / "metadata" / "research_corpora_five_manifest.jsonl",
    }


def export_csemotions_parquet_to_wav(hub_data_dir: Path, export_dir: Path) -> int:
    """Decode HF parquet audio bytes and write WAVs via soundfile; return row count."""
    import soundfile as sf
    from datasets import Audio, load_dataset

    pattern = str(hub_data_dir / "train-*.parquet")
    if not list(hub_data_dir.glob("train-*.parquet")):
        print(f"CSEMOTIONS parquet not found under {hub_data_dir}", file=sys.stderr)
        return 0

    ds = load_dataset("parquet", data_files=pattern, split="train").cast_column("audio", Audio(decode=False))
    n = 0
    for i, ex in enumerate(ds):
        audio = ex.get("audio") or {}
        b = audio.get("bytes")
        if not b:
            continue
        data, sr = sf.read(io.BytesIO(b))
        import numpy as np

        x = np.asarray(data, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        spk = str(ex.get("speaker") or "unknown").replace("/", "_")
        emo = str(ex.get("emotion") or "na").replace("/", "_")
        name = f"{spk}_{emo}_{i:05d}.wav"
        out = export_dir / "csemotions" / spk / name
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), x, int(sr), subtype="PCM_16")
        n += 1
    return n


def iter_esd_rows(esd_root: Path):
    # unzip layout: esd/Emotion Speech Dataset/{spk}/{Emotion}/*.wav
    base = esd_root / "Emotion Speech Dataset"
    if not base.is_dir():
        return
    for wav in base.rglob("*.wav"):
        if "__MACOSX" in wav.parts or wav.name.startswith("._"):
            continue
        rel = wav.relative_to(esd_root)
        emo = wav.parent.name
        spk = wav.parent.parent.name
        yield {
            "corpus_id": "ESD",
            "source_name": "ESD",
            "license": "research_use_sign_license",
            "language": "zh",
            "audio_path": str(wav.resolve()),
            "relative_path": str(rel).replace("\\", "/"),
            "speaker_id": spk,
            "emotion_label": emo,
            "emotion_primary": None,
            "emotion_source": "A",
            "transcript": "",
            "scene_bucket": "S1",
            "speech_only": True,
            "has_speech": True,
            "music_dominant": False,
            "background_hint": "ESD 录音室情感语料。",
        }


def iter_m3ed_rows(m3ed_root: Path):
    d = m3ed_root / "modality_speech"
    if not d.is_dir():
        return
    for wav in d.glob("*.wav"):
        rel = wav.relative_to(m3ed_root)
        yield {
            "corpus_id": "M3ED",
            "source_name": "M3ED",
            "license": "research_ACL2022_check_github",
            "language": "zh",
            "audio_path": str(wav.resolve()),
            "relative_path": str(rel).replace("\\", "/"),
            "speaker_id": "",
            "emotion_label": None,
            "emotion_primary": None,
            "emotion_source": "C",
            "transcript": "",
            "scene_bucket": "S10",
            "speech_only": True,
            "has_speech": True,
            "music_dominant": False,
            "background_hint": "影视剧对白切片（对齐计划 S10）；情绪标签需对齐官方标注表。",
        }


def iter_emotiontalk_rows(et_root: Path):
    wav_root = et_root / "Audio" / "wav"
    json_root = et_root / "Audio" / "json"
    if not wav_root.is_dir():
        return
    for wav in wav_root.rglob("*.wav"):
        rel_wav = wav.relative_to(wav_root)
        jpath = json_root / rel_wav.with_suffix(".json")
        row = {
            "corpus_id": "EmotionTalk",
            "source_name": "BAAI/Emotiontalk",
            "license": "CC-BY-NC-SA-4.0",
            "language": "zh",
            "audio_path": str(wav.resolve()),
            "relative_path": str(wav.relative_to(et_root)).replace("\\", "/"),
            "speaker_id": "",
            "emotion_label": None,
            "emotion_primary": None,
            "emotion_source": "A",
            "transcript": "",
            "scene_bucket": "S1",
            "speech_only": True,
            "has_speech": True,
            "music_dominant": False,
            "background_hint": "对话棚录/近讲；见 JSON 内 caption。",
        }
        if jpath.is_file():
            try:
                meta = json.loads(jpath.read_text(encoding="utf-8"))
                row["transcript"] = meta.get("content") or ""
                row["emotion_label"] = meta.get("emotion_result")
                row["speaker_id"] = str(meta.get("speaker_id") or "")
            except (json.JSONDecodeError, OSError):
                pass
        yield row


def _resolve_ch_sims_mp4(base: Path, video_id: str, clip_id: str) -> Path | None:
    raw = base / "Raw" / video_id
    if not raw.is_dir():
        return None
    cid = clip_id.strip()
    candidates: list[Path] = [raw / f"{cid}.mp4"]
    if cid.isdigit():
        n = int(cid)
        candidates.extend([raw / f"{n:04d}.mp4", raw / f"{n:05d}.mp4"])
    for p in candidates:
        if p.is_file():
            return p
    return None


def iter_ch_sims_rows(ch_root: Path):
    """Register meta.csv rows joined to Raw/{video_id}/{clip_id}.mp4."""
    for meta_path in ch_root.rglob("meta.csv"):
        base = meta_path.parent
        raw_root = base / "Raw"
        if not raw_root.is_dir():
            continue
        with open(meta_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                vid = (r.get("video_id") or "").strip()
                cid = (r.get("clip_id") or "").strip()
                if not vid or not cid:
                    continue
                mp4 = _resolve_ch_sims_mp4(base, vid, cid)
                if mp4 is None:
                    continue
                yield {
                    "corpus_id": "CH-SIMS-v2",
                    "source_name": "CH-SIMS-v2",
                    "license": "research_check_THUIAR",
                    "language": "zh",
                    "audio_path": str(mp4.resolve()),
                    "relative_path": str(mp4.relative_to(ch_root)).replace("\\", "/"),
                    "modality": "video_mp4",
                    "speaker_id": "",
                    "emotion_label": r.get("annotation"),
                    "valence": r.get("label"),
                    "label_T": r.get("label_T"),
                    "label_A": r.get("label_A"),
                    "label_V": r.get("label_V"),
                    "emotion_primary": None,
                    "emotion_source": "A",
                    "transcript": r.get("text") or "",
                    "scene_bucket": "S4",
                    "speech_only": False,
                    "has_speech": True,
                    "music_dominant": False,
                    "background_hint": "多模态情感；回归标签见 label / label_TAV。",
                    "video_id": vid,
                    "clip_id": cid,
                    "mode": r.get("mode"),
                }


def iter_csemotions_export_rows(export_root: Path):
    base = export_root / "csemotions"
    if not base.is_dir():
        return
    for wav in base.rglob("*.wav"):
        if "__MACOSX" in wav.parts:
            continue
        rel = wav.relative_to(export_root)
        parts = wav.parts
        spk = wav.parent.name
        stem = wav.stem
        emo = "unknown"
        if "_" in stem:
            bits = stem.split("_")
            if len(bits) >= 2:
                emo = bits[1]
        yield {
            "corpus_id": "CSEMOTIONS",
            "source_name": "AIDC-AI/CSEMOTIONS",
            "license": "Apache-2.0",
            "language": "zh",
            "audio_path": str(wav.resolve()),
            "relative_path": str(rel).replace("\\", "/"),
            "speaker_id": spk,
            "emotion_label": emo,
            "emotion_primary": None,
            "emotion_source": "A",
            "transcript": "",
            "scene_bucket": "S1",
            "speech_only": True,
            "has_speech": True,
            "music_dominant": False,
            "background_hint": "由 Hub parquet 解码导出的 WAV。",
        }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-csemotions-export", action="store_true", help="Do not decode parquet to WAV (reuse existing export).")
    p.add_argument("--csemotions-only-export", action="store_true", help="Only run CSEMOTIONS parquet export then exit.")
    return p.parse_args()


def main():
    args = parse_args()
    paths = default_paths()
    paths["out_manifest"].parent.mkdir(parents=True, exist_ok=True)

    if args.csemotions_only_export:
        n = export_csemotions_parquet_to_wav(paths["hub_csemotions_data"], paths["csemotions_export"])
        print(f"CSEMOTIONS export rows: {n}", file=sys.stderr)
        return

    if not args.skip_csemotions_export:
        if list(paths["hub_csemotions_data"].glob("train-*.parquet")):
            print("Exporting CSEMOTIONS parquet → WAV (may take several minutes)...", file=sys.stderr)
            export_csemotions_parquet_to_wav(paths["hub_csemotions_data"], paths["csemotions_export"])
        else:
            print("Skipping CSEMOTIONS export: parquet not found.", file=sys.stderr)

    counts: dict[str, int] = {}
    total = 0
    with open(paths["out_manifest"], "w", encoding="utf-8") as out:
        for name, it in [
            ("ESD", iter_esd_rows(paths["esd"])),
            ("M3ED", iter_m3ed_rows(paths["m3ed"])),
            ("EmotionTalk", iter_emotiontalk_rows(paths["emotiontalk"])),
            ("CH-SIMS-v2", iter_ch_sims_rows(paths["ch_sims"])),
            ("CSEMOTIONS", iter_csemotions_export_rows(paths["csemotions_export"])),
        ]:
            c = 0
            for row in it:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                c += 1
                total += 1
            counts[name] = c
            print(f"{name}: {c} rows", file=sys.stderr)

    summary = {
        "manifest_path": str(paths["out_manifest"]),
        "total_rows": total,
        "per_corpus": counts,
        "research_corpora_root": str(paths["research_corpora"]),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
