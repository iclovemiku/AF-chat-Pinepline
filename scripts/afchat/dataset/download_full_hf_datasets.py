"""
Download full Hugging Face dataset repos to local disk (research use).

  HF_USE_MIRROR=0 HF_HOME="$PWD/.cache/huggingface" \\
    python scripts/afchat/dataset/download_full_hf_datasets.py

CSEMOTIONS: public dataset.
EmotionTalk (BAAI/Emotiontalk): gated — log in with `huggingface-cli login` or set HF_TOKEN,
  and accept the dataset terms on https://huggingface.co/datasets/BAAI/Emotiontalk

Uses huggingface_hub.snapshot_download with resume support.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import hf_connectivity

hf_connectivity.configure_hf_hub_early()

from huggingface_hub import snapshot_download


def parse_args():
    repo_root = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(description="Full HF dataset snapshot download.")
    p.add_argument(
        "--output-root",
        default=str(repo_root / "data" / "afchat" / "raw_sources" / "hub_datasets"),
        help="Parent directory for dataset folders.",
    )
    p.add_argument(
        "--only",
        choices=("csemotions", "emotiontalk", "both"),
        default="both",
        help="Which dataset to fetch.",
    )
    p.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN", ""),
        help="Optional HF token for gated datasets (or set HF_TOKEN).",
    )
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.output_root)
    out.mkdir(parents=True, exist_ok=True)

    explicit_token = args.token.strip() or None

    jobs = []
    if args.only in ("csemotions", "both"):
        jobs.append(
            (
                "AIDC-AI/CSEMOTIONS",
                out / "AIDC-AI_CSEMOTIONS",
                False,
            )
        )
    if args.only in ("emotiontalk", "both"):
        jobs.append(
            (
                "BAAI/Emotiontalk",
                out / "BAAI_Emotiontalk",
                True,
            )
        )

    for repo_id, local_dir, needs_auth in jobs:
        print(f"\n=== snapshot_download {repo_id} -> {local_dir} ===", file=sys.stderr)
        local_dir.mkdir(parents=True, exist_ok=True)
        if needs_auth:
            dl_token = explicit_token or True  # True uses HF CLI / keyring cache
        else:
            dl_token = False
        try:
            path = snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(local_dir),
                token=dl_token,
            )
            print(f"OK: {path}", file=sys.stderr)
        except Exception as e:
            print(f"FAILED {repo_id}: {e}", file=sys.stderr)
            if needs_auth:
                print(
                    "EmotionTalk is gated: accept terms on "
                    "https://huggingface.co/datasets/BAAI/Emotiontalk then "
                    "`hf auth login` (or huggingface-cli login) or export HF_TOKEN=...",
                    file=sys.stderr,
                )
            raise


if __name__ == "__main__":
    main()
