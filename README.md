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

## Notes

- Most scripts are still standalone entry points meant to be run with `python <script>.py`.
- Several scripts depend on external audio/model paths under `/mnt/...`; those environment-specific paths were left as-is unless they referenced repo directories that were reorganized here.
- `local_api_logger` now lives at `scripts/afchat/api/local_api_logger/`. See `docs/local_api_logger_quickstart.md`.
