"""
Multi-scene empathetic sourcing: 按 sourcing_quota_reference.json 的 S1–S10 比例，从多个 HF 源各取一段数量。

- S1: CSEMOTIONS（棚录 + 情绪标签 A）
- S2–S10: 见 data/afchat/metadata/multiscene_hf_routing.json（多为声学代理，非完美场景还原）

依赖: pip install datasets torch（CPU 即可）; 部分环境还需 torchcodec（datasets 4.x Audio 列）。

HF 连通性: 在 import datasets 之前应用 hf_connectivity.configure_hf_hub_early()（见 hf_connectivity.py）。
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import hf_connectivity

hf_connectivity.configure_hf_hub_early()

from datasets import Audio, load_dataset

from sourcing_quota import csemotions_label_targets, default_repo_quota_path, load_quota_reference, scene_targets

# 复用 Wave1 中的 CSEMOTIONS 工具函数
import build_empathetic_sourcing_manifest as wave1

CSEMOTIONS_SOURCE = "AIDC-AI/CSEMOTIONS"


def parse_args():
    repo_root = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(description="Multi-scene HF sourcing (S1–S10 × total N).")
    p.add_argument("--total", type=int, default=3000)
    p.add_argument("--quota-file", default=str(default_repo_quota_path()))
    p.add_argument(
        "--routing-file",
        default=str(repo_root / "data" / "afchat" / "metadata" / "multiscene_hf_routing.json"),
    )
    p.add_argument(
        "--output-root",
        default=str(repo_root / "data" / "afchat" / "raw_sources" / "empathetic_multiscene_wave"),
    )
    p.add_argument(
        "--output-manifest",
        default=str(repo_root / "data" / "afchat" / "metadata" / "empathetic_multiscene_manifest.jsonl"),
    )
    p.add_argument(
        "--report-json",
        default=str(repo_root / "data" / "afchat" / "metadata" / "empathetic_multiscene_report.json"),
    )
    p.add_argument("--hf-home", default=str(repo_root / ".cache" / "huggingface"))
    p.add_argument("--max-passes", type=int, default=20)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--resume",
        action="store_true",
        help="若 manifest 已存在，按 scene_bucket 统计已下载条数，仅补足缺口（用于断网后续跑）。",
    )
    p.add_argument(
        "--force-fresh",
        action="store_true",
        help="忽略已有 manifest，从头下载（会覆盖 manifest/report；慎用）。",
    )
    return p.parse_args()


def safe_snip(s: str, n: int = 80) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[: n - 3] + "..."


def safe_text(value) -> str:
    if value is None:
        return ""
    return re.sub(r"\s{2,}", " ", str(value).replace("\n", " ").replace("\r", " ")).strip()


def open_stream(dataset_id: str, config: str | None, split: str, *, decode: bool = False):
    kw: dict = {"split": split, "streaming": True}
    if config:
        kw["name"] = config
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            return load_dataset(dataset_id, **kw).cast_column("audio", Audio(decode=decode))
        except Exception as e:
            last_err = e
            time.sleep(min(8, 2**attempt))
    raise last_err  # type: ignore[misc]


def write_audio_payload(output_abs: Path, audio_obj, *, dry_run: bool) -> None:
    """支持 parquet 内嵌 bytes，或 hf 流式仅有 AudioDecoder（bytes 为空）的情况。"""
    if dry_run:
        return
    wave1.ensure_parent(output_abs)
    if output_abs.exists():
        return
    if isinstance(audio_obj, dict) and audio_obj.get("bytes"):
        wave1.write_audio_bytes(output_abs, audio_obj)
        return
    dec = audio_obj
    if hasattr(dec, "get_all_samples"):
        samples = dec.get_all_samples()
        tensor = samples.data
        if hasattr(tensor, "detach"):
            tensor = tensor.detach().cpu()
        arr = tensor.numpy().squeeze()
        if arr.ndim > 1:
            arr = arr.mean(axis=0)
        sr = int(samples.sample_rate)
        buf = io.BytesIO()
        sf.write(buf, np.asarray(arr, dtype=np.float32), sr, format="WAV", subtype="PCM_16")
        with open(output_abs, "wb") as handle:
            handle.write(buf.getvalue())
        return
    raise ValueError("unsupported audio payload")


def load_existing_manifest(manifest_path: Path) -> tuple[list[dict], Counter]:
    if not manifest_path.exists():
        return [], Counter()
    rows: list[dict] = []
    counts: Counter[str] = Counter()
    with open(manifest_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows.append(row)
            counts[row.get("scene_bucket", "?")] += 1
    return rows, counts


def write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_report_partial(
    path: Path,
    *,
    total_requested: int,
    scene_targets: dict,
    per_scene_actual: Counter,
    shortfalls: dict,
    routing_file: str,
    output_root: str,
    manifest_path: str,
    note: str | None = None,
) -> None:
    report = {
        "total_requested": total_requested,
        "scene_targets": scene_targets,
        "per_scene_actual": dict(per_scene_actual),
        "manifest_rows": sum(per_scene_actual.values()),
        "shortfalls": shortfalls,
        "routing_file": routing_file,
        "output_root": output_root,
        "manifest_path": manifest_path,
        "partial": True,
        "notes": [
            "S1 使用 CSEMOTIONS 情绪标签 A；S2–S10 多为声学代理 + emotion_source=C。",
            "partial=true 表示可能尚未跑完所有场景；成功结束后会再写入 partial=false。",
        ],
    }
    if note:
        report["notes"].append(note)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)


def transcript_from_example(ex: dict) -> str:
    for key in ("text", "sentence", "transcription", "content", "label"):
        v = ex.get(key)
        if v is not None and str(v).strip():
            return safe_snip(safe_text(str(v)))
    return "无"


def collect_generic_scene(
    scene: str,
    meta: dict,
    count: int,
    output_root: Path,
    rel_prefix: str,
    dry_run: bool,
    max_passes: int,
    loader: str,
) -> list[dict]:
    """Nexdata / plain HF rows with audio.bytes."""
    rows: list[dict] = []
    ds_id = meta["hf_dataset"]
    config = meta.get("config")
    split = meta.get("split", "train")
    remaining = count

    for _ in range(max_passes):
        if remaining <= 0:
            break
        ds = open_stream(ds_id, config, split, decode=True)
        for ex in ds:
            if remaining <= 0:
                break
            audio_obj = ex.get("audio")
            if audio_obj is None:
                continue
            idx = len(rows)
            if isinstance(audio_obj, dict):
                raw_path = audio_obj.get("path") or f"{scene}_{idx:05d}.wav"
            else:
                raw_path = f"{scene}_{idx:05d}.wav"
            safe_name = re.sub(r"[^\w.\-]+", "_", str(raw_path).split("/")[-1])[:120]
            if not safe_name.endswith(".wav"):
                safe_name += ".wav"
            output_rel = f"{rel_prefix}/{scene}/{safe_name}"
            output_abs = output_root / output_rel
            try:
                write_audio_payload(output_abs, audio_obj, dry_run=dry_run)
            except (ValueError, OSError, RuntimeError):
                continue

            tr = transcript_from_example(ex)
            noisy_scene = scene in ("S5", "S7", "S9")
            rows.append(
                {
                    "audio_path": str(output_abs) if not dry_run else "",
                    "relative_path": output_rel,
                    "source_name": ds_id.split("/")[-1],
                    "license": meta.get("license", ""),
                    "language": meta.get("language", "zh"),
                    "transcript": tr,
                    "emotion_label": "",
                    "affect_profile": "",
                    "speech_only": not noisy_scene,
                    "has_speech": tr != "无",
                    "music_dominant": False,
                    "background_hint": meta.get("background_hint", ""),
                    "speaker_id": "unknown",
                    "start_sec": None,
                    "end_sec": None,
                    "scene_bucket": scene,
                    "emotion_primary": "E1",
                    "emotion_source": "C",
                    "sourcing_wave": "multiscene_hf_v1",
                    "scene_acoustic_proxy": True,
                }
            )
            remaining -= 1
    return rows


def collect_minds14(
    scene: str,
    meta: dict,
    count: int,
    output_root: Path,
    rel_prefix: str,
    dry_run: bool,
    max_passes: int,
) -> list[dict]:
    rows: list[dict] = []
    ds_id = meta["hf_dataset"]
    config = meta["config"]
    split = meta.get("split", "train")
    remaining = count
    for _ in range(max_passes):
        if remaining <= 0:
            break
        ds = open_stream(ds_id, config, split, decode=False)
        for ex in ds:
            if remaining <= 0:
                break
            audio_obj = ex.get("audio") or {}
            if isinstance(audio_obj, dict) and not audio_obj.get("bytes"):
                continue
            idx = len(rows)
            raw_path = ex.get("path") or audio_obj.get("path") or f"{scene}_{idx:05d}.wav"
            safe_name = re.sub(r"[^\w.\-]+", "_", str(raw_path).split("/")[-1])[:120]
            if not safe_name.endswith(".wav"):
                safe_name += ".wav"
            output_rel = f"{rel_prefix}/{scene}/{safe_name}"
            output_abs = output_root / output_rel
            if not dry_run:
                wave1.write_audio_bytes(output_abs, audio_obj)
            tr = safe_text(ex.get("transcription") or "")
            rows.append(
                {
                    "audio_path": str(output_abs) if not dry_run else "",
                    "relative_path": output_rel,
                    "source_name": "minds14_zh-CN",
                    "license": meta.get("license", ""),
                    "language": meta.get("language", "zh"),
                    "transcript": tr or "无",
                    "emotion_label": "",
                    "affect_profile": "",
                    "speech_only": True,
                    "has_speech": bool(tr),
                    "music_dominant": False,
                    "background_hint": meta.get("background_hint", ""),
                    "speaker_id": "unknown",
                    "start_sec": None,
                    "end_sec": None,
                    "scene_bucket": scene,
                    "emotion_primary": "E1",
                    "emotion_source": "C",
                    "sourcing_wave": "multiscene_hf_v1",
                    "scene_acoustic_proxy": True,
                }
            )
            remaining -= 1
    return rows


def main():
    args = parse_args()
    os.environ["HF_HOME"] = args.hf_home
    ref = load_quota_reference(args.quota_file)
    with open(args.routing_file, "r", encoding="utf-8") as f:
        routing = json.load(f)

    total = args.total
    scene_targets_map = scene_targets(total, ref)

    out_root = Path(args.output_root)
    out_manifest = Path(args.output_manifest)
    out_report = Path(args.report_json)
    out_root.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    if (
        out_manifest.exists()
        and not args.dry_run
        and not args.resume
        and not args.force_fresh
    ):
        print(
            "Refusing to overwrite existing manifest. Use --resume to fill gaps, "
            "or --force-fresh / delete the manifest file:\n  "
            + str(out_manifest),
            file=sys.stderr,
        )
        sys.exit(2)

    all_rows: list[dict] = []
    per_scene_existing: Counter[str] = Counter()
    if args.resume and out_manifest.exists():
        all_rows, per_scene_existing = load_existing_manifest(out_manifest)

    shortfalls: dict[str, dict] = {}
    rel_prefix = "clips"

    def scene_need(sk: str) -> int:
        tgt = scene_targets_map.get(sk, 0)
        if tgt <= 0:
            return 0
        return max(0, tgt - per_scene_existing.get(sk, 0))

    def flush_progress(note: str | None = None) -> None:
        per_now = Counter()
        for row in all_rows:
            per_now[row.get("scene_bucket", "?")] += 1
        if not args.dry_run:
            write_manifest(out_manifest, all_rows)
        write_report_partial(
            out_report,
            total_requested=total,
            scene_targets=dict(scene_targets_map),
            per_scene_actual=per_now,
            shortfalls=shortfalls,
            routing_file=args.routing_file,
            output_root=str(out_root),
            manifest_path=str(out_manifest),
            note=note,
        )

    # ---- S1 CSEMOTIONS ----
    s1_need = scene_need("S1")
    if s1_need > 0:
        remaining = csemotions_label_targets(s1_need)
        try:
            s1_rows, leftover = wave1.fill_csemotions(
                dict(remaining),
                output_root=out_root,
                subdir=f"{rel_prefix}/S1_csemotions",
                dry_run=args.dry_run,
                max_passes=args.max_passes,
            )
            all_rows.extend(s1_rows)
            per_scene_existing["S1"] = per_scene_existing.get("S1", 0) + len(s1_rows)
            if sum(leftover.values()) > 0:
                shortfalls["S1"] = {"target": s1_need, "got": len(s1_rows), "leftover_slots": leftover}
        except Exception as e:
            shortfalls["S1"] = {"target": s1_need, "error": f"{type(e).__name__}: {e}"}
        flush_progress("after S1")

    scenes_meta: dict = routing.get("scenes") or {}

    for scene_key in ["S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10"]:
        need = scene_need(scene_key)
        if need <= 0:
            continue
        meta = scenes_meta.get(scene_key)
        if not meta:
            shortfalls[scene_key] = {"target": need, "error": "missing routing"}
            flush_progress(f"skip {scene_key}")
            continue
        if meta.get("status") == "deprecated_hf_proxy" or not meta.get("hf_dataset"):
            shortfalls[scene_key] = {
                "target": need,
                "skipped": "routing_has_no_hf_dataset; use Wave2 authorized sources (docs/chinese_emotional_audio_expansion.md Wave2 section)",
            }
            flush_progress(f"skip {scene_key} wave2")
            continue
        loader = meta.get("loader", "generic_audio")
        try:
            if scene_key == "S4" and loader == "minds14":
                got = collect_minds14(
                    scene_key, meta, need, out_root, rel_prefix, args.dry_run, args.max_passes
                )
            elif loader in ("generic_audio", "generic_audio_label"):
                got = collect_generic_scene(
                    scene_key, meta, need, out_root, rel_prefix, args.dry_run, args.max_passes, loader
                )
            else:
                shortfalls[scene_key] = {"target": need, "error": f"unknown loader {loader}"}
                flush_progress(f"unknown loader {scene_key}")
                continue
            all_rows.extend(got)
            per_scene_existing[scene_key] = per_scene_existing.get(scene_key, 0) + len(got)
            if len(got) < need:
                shortfalls[scene_key] = {"target": need, "got": len(got)}
        except Exception as e:
            shortfalls[scene_key] = {"target": need, "error": f"{type(e).__name__}: {e}"}
        flush_progress(f"after {scene_key}")

    per_final = Counter()
    for row in all_rows:
        per_final[row.get("scene_bucket", "?")] += 1

    report = {
        "total_requested": total,
        "scene_targets": scene_targets_map,
        "per_scene_actual": dict(per_final),
        "manifest_rows": len(all_rows),
        "shortfalls": shortfalls,
        "routing_file": args.routing_file,
        "output_root": str(out_root),
        "manifest_path": str(out_manifest),
        "partial": False,
        "resume": args.resume,
        "notes": [
            "S1 使用 CSEMOTIONS 情绪标签 A；S2–S10 多为声学代理 + emotion_source=C，详见 multiscene_hf_routing.json。",
            "需安装 torch（及必要时 torchcodec）；HF 超时/镜像见 hf_connectivity.py。",
            "中断后可使用 --resume 续跑。",
        ],
    }
    if not args.dry_run:
        write_manifest(out_manifest, all_rows)
    with open(out_report, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
