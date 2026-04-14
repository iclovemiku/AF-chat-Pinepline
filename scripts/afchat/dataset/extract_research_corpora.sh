#!/usr/bin/env bash
# Extract five corpora into data/afchat/raw_sources/research_corpora/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
DATA="$ROOT/data"
RC="$ROOT/data/afchat/raw_sources/research_corpora"

mkdir -p "$RC/esd" "$RC/m3ed" "$RC/emotiontalk" "$RC/ch_sims_v2"

echo "[1/5] ESD zip..."
unzip -q -o "$DATA/Emotional Speech Dataset (ESD).zip" -d "$RC/esd"

echo "[2/5] M3ED audio tar.gz..."
tar -xzf "$DATA/m3ed_raw_utts_audio.tar.gz" -C "$RC/m3ed"

echo "[3/5] EmotionTalk Audio.tar (large)..."
tar -xf "$ROOT/data/afchat/raw_sources/hub_datasets/BAAI_Emotiontalk/Audio.tar" -C "$RC/emotiontalk"

echo "[4/5] CH-SIMS v2 — unzip all *.zip in data/CH-SIMS v2/ ..."
SIMDIR="$DATA/CH-SIMS v2"
if [[ -d "$SIMDIR" ]]; then
  shopt -s nullglob
  for z in "$SIMDIR"/*.zip; do
    base="$(basename "$z" .zip)"
    base="${base//[^A-Za-z0-9._-]/_}"
    dest="$RC/ch_sims_v2/$base"
    mkdir -p "$dest"
    echo "  -> $base"
    unzip -q -o "$z" -d "$dest"
  done
  shopt -u nullglob
fi

echo "[5/5] CSEMOTIONS: Hub snapshot is already parquet under hub_datasets/AIDC-AI_CSEMOTIONS (WAV export via build_research_corpora_five_manifest.py)."
echo "Done. Next: python scripts/afchat/dataset/build_research_corpora_five_manifest.py"
