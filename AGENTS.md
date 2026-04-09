# AGENTS.md

## Cursor Cloud specific instructions

### Overview

This is a collection of standalone Python scripts for an audio ML data pipeline ("AF-chat"). It is **not** a deployable application or service — it's a loose collection of data processing, audio ML inference, and dataset generation scripts. There is no `requirements.txt`, `pyproject.toml`, `setup.py`, `Dockerfile`, or `Makefile`.

### Architecture

- **Root scripts**: Audio processing (`Process_diarization.py`), speaker verification (`weaspeaker_process.py`), audio embedding (`audio_to_vectors.py`), model downloading (`download_model*.py`), S3 upload/download (`s3-uploader.py`, `s3_downloader.py`), JSONL conversion (`convert_audiocaps_to_jsonl.py`), model inference (`inference_qwen3_omini_batch.py`)
- **`data_generation/`**: Text/dialogue extraction, segmentation, and filtering scripts
- **`聚类数据/`**: Clustering data scripts, API logger scripts (GPT/Gemini-based generation, captioning, judging), test set selection
- **`AF-chat测试集/`**: Test set JSONL files (Git LFS pointers)

### Dependencies

Scripts are split into two tiers:

1. **CPU-safe** (installable without GPU): `tqdm`, `requests`, `numpy`, `pandas`, `jiwer`, `pypinyin`, `ruff` (linter)
2. **GPU-required** (need NVIDIA GPU + CUDA): `torch`, `transformers`, `whisper`/`whisperx`, `pyannote.audio`, `wespeaker`, `librosa`, `soundfile`, `pydub`, `mutagen`, `scipy`

Only CPU-safe dependencies are installed in the Cloud Agent environment. GPU-dependent scripts will fail on import.

### Lint

```bash
ruff check .
```

The codebase has ~200 pre-existing lint warnings (unused imports, bare excepts, etc.). These are not introduced by agent changes.

### Running scripts

All scripts have hardcoded absolute paths under `/mnt/data1/xyj/dirization/` and embedded credentials/proxies for a Huawei internal environment. To run them locally, paths and credentials must be parameterized. The `data_generation/` scripts can be adapted to work with local relative paths.

### Data files

`.jsonl`, `.json`, and `.parquet` files are tracked via Git LFS (see `.gitattributes`). They appear as LFS pointers unless `git lfs pull` has been run.

### Testing

There are no automated tests (no test framework, no CI/CD). Validation is done by running individual scripts against audio data on GPU servers. For agent purposes, test the core Python logic (JSON processing, regex extraction, filtering functions) using inline Python verification scripts.
