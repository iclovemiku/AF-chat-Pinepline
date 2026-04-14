#!/usr/bin/env bash
# 拓源计划 Wave 1：从 Hugging Face CSEMOTIONS 按比例拉取约 3000 条（情绪标签 A，场景均为 S1 棚录近讲）。
# 依赖：已安装 Python 依赖（datasets 等），网络可用；可选 HF 登录（本数据集为公开）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
cd "$ROOT"
PY="${PYTHON:-python3}"
echo "HF_HOME=$HF_HOME"
echo "ROOT=$ROOT"
exec "$PY" scripts/afchat/dataset/build_empathetic_sourcing_manifest.py \
  --total 3000 \
  --output-root "$ROOT/data/afchat/raw_sources/empathetic_sourcing_wave1" \
  --output-manifest "$ROOT/data/afchat/metadata/empathetic_sourcing_manifest.jsonl" \
  --report-json "$ROOT/data/afchat/metadata/empathetic_sourcing_report.json" \
  --hf-home "$HF_HOME" \
  "$@"
