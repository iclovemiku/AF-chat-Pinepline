# AF-chat Pipeline

This repository is a script-based workspace for AF-chat style audio dialogue data:

- build and filter AF-chat datasets
- run API-based and local multimodal inference
- evaluate model outputs
- process audio / diarization / speaker-related assets
- generate dialogue text artifacts

## Repository layout

```text
.
├── data/
│   ├── afchat/
│   │   ├── datasets/         # AF-chat JSONL datasets and filtered subsets
│   │   ├── metadata/         # metadata JSONL / JSON files
│   │   └── test_sets/        # candidate / verified / final evaluation sets
│   └── dialogue_generation/
│       ├── output_dialogues/ # generated dialogue txt files
│       └── source_jsonl/     # source JSONL files for dialogue export
├── docs/
│   ├── README.md                         # index of docs/
│   ├── research_corpora_inventory.md
│   ├── empathetic_voice_sourcing_plan.md
│   ├── chinese_emotional_audio_expansion.md
│   ├── wavpub_internal_test_quickstart.md
│   └── local_api_logger_quickstart.md
├── scripts/
│   ├── afchat/
│   │   ├── api/             # API generation / evaluation scripts
│   │   └── dataset/         # dataset cleanup / selection utilities
│   └── data_generation/     # dialogue export / segmentation scripts
└── tools/
    ├── audio/               # audio preprocessing / diarization utilities
    ├── inference/           # local model batch inference
    ├── models/              # model download helpers
    └── storage/             # object storage upload / download
```

## Key directories

- `scripts/afchat/dataset/`: AF-chat dataset cleaning, test-set selection, decontamination
- `scripts/afchat/api/`: GPT/Gemini generation, verification, judging, and `local_api_logger`
- `scripts/data_generation/`: JSONL-to-text conversion and dialogue segmentation helpers
- `tools/audio/`: diarization, vectorization, speaker/text processing
- `tools/inference/`: local multimodal batch inference
- `data/`: checked-in datasets and generated artifacts that belong to the repo

## Version control and large files

This repo is intended to hold **code, docs, and metadata** (manifests, stats JSON, smaller JSONL). **Raw and derived audio** (`data/afchat/raw_sources/…`, CH-SIMS staging, ffmpeg WAV export trees) are **gitignored** so pushes stay small and GitHub limits are respected.

- Regenerate local audio from official dataset downloads plus `scripts/afchat/dataset/` (see `docs/research_corpora_inventory.md`).
- A few **very large** JSON/JSONL files are ignored (see `.gitignore`); to share them, use **Git LFS** (`git lfs install` then `git lfs track '<path>'`) or **object storage / netdisk**, not plain Git.

## Notes

- Most scripts are still standalone entry points meant to be run with `python <script>.py`.
- Several scripts depend on external audio/model paths under `/mnt/...`; those environment-specific paths were left as-is unless they referenced repo directories that were reorganized here.
- `local_api_logger` now lives at `scripts/afchat/api/local_api_logger/`. See `docs/local_api_logger_quickstart.md`.
- Doc index: `docs/README.md`. For Chinese emotional-audio expansion (includes **Wave2** real-scene sourcing), see `docs/chinese_emotional_audio_expansion.md`, the sourcing plan `docs/empathetic_voice_sourcing_plan.md`, and scripts under `scripts/afchat/dataset/` (primary S1 pull: `run_empathetic_sourcing_3000.sh`; optional multiscene tooling: `run_multiscene_sourcing_3000.sh`, `requirements-sourcing.txt`).
- For `dataset.wav.pub` internal-test onboarding, see `docs/wavpub_internal_test_quickstart.md`.
- For Hugging Face replacement sources (`CSEMOTIONS` / `EmotionTalk` metadata-only), use `scripts/afchat/dataset/build_hf_emotional_replacement_manifest.py`.
