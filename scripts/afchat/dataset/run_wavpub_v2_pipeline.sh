#!/usr/bin/env bash
set -euo pipefail

INPUT_ROOT="${1:-data/afchat/raw_sources/wavpub_eval}"
SAMPLE_SIZE="${2:-500}"
INDEX_FILE="${3:-}"

RAW_MANIFEST="data/afchat/metadata/wavpub_eval_manifest_raw.jsonl"
PREFILTERED_MANIFEST="data/afchat/metadata/wavpub_eval_manifest_prefiltered.jsonl"
REJECTED_MANIFEST="data/afchat/metadata/wavpub_eval_manifest_rejected.jsonl"
FINAL_MANIFEST="data/afchat/metadata/wavpub_eval_manifest.jsonl"
FINAL_REPORT="data/afchat/metadata/wavpub_eval_manifest_report.json"

echo "[1/3] Build wavpub manifest..."
if [[ -n "${INDEX_FILE}" ]]; then
  python3 scripts/afchat/dataset/build_wavpub_manifest.py \
    --input-root "${INPUT_ROOT}" \
    --index-file "${INDEX_FILE}" \
    --output-manifest "${RAW_MANIFEST}"
else
  python3 scripts/afchat/dataset/build_wavpub_manifest.py \
    --input-root "${INPUT_ROOT}" \
    --output-manifest "${RAW_MANIFEST}"
fi

echo "[2/3] Prefilter clips..."
python3 scripts/afchat/dataset/prefilter_chinese_emotional_audio.py \
  --input-manifest "${RAW_MANIFEST}" \
  --output-manifest "${PREFILTERED_MANIFEST}" \
  --rejected-manifest "${REJECTED_MANIFEST}" \
  --allow-missing-transcript \
  --allow-music-dominant

echo "[3/3] Sample pilot manifest..."
python3 scripts/afchat/dataset/run_chinese_emotional_pilot.py \
  --input-manifest "${PREFILTERED_MANIFEST}" \
  --output-manifest "${FINAL_MANIFEST}" \
  --report-json "${FINAL_REPORT}" \
  --sample-size "${SAMPLE_SIZE}"

echo "Done."
echo "Final manifest: ${FINAL_MANIFEST}"
echo "Report: ${FINAL_REPORT}"
