#!/usr/bin/env bash
# 按 sourcing_quota_reference.json 的 S1–S10 比例，从多个 HF 源共下载约 3000 条（见 multiscene_hf_routing.json）。
# 依赖：requirements-sourcing.txt（含 torch，CPU 即可）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
# 镜像与超时：shell 层 + Python 内 hf_connectivity.configure_hf_hub_early() 双保险
export HF_USE_MIRROR="${HF_USE_MIRROR:-1}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-600}"
cd "$ROOT"
PY="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$PY" ]]; then PY="python3"; fi
exec "$PY" scripts/afchat/dataset/build_multiscene_sourcing_manifest.py \
  --total 3000 \
  --output-root "$ROOT/data/afchat/raw_sources/empathetic_multiscene_wave" \
  --output-manifest "$ROOT/data/afchat/metadata/empathetic_multiscene_manifest.jsonl" \
  --report-json "$ROOT/data/afchat/metadata/empathetic_multiscene_report.json" \
  --hf-home "$HF_HOME" \
  "$@"
