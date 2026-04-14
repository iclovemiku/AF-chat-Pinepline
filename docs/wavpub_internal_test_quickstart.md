# wavpub 内部测试接入（500条）

本说明用于你尚未拿到 `dataset.wav.pub` 数据包时的预接入准备，目标是拿到包后快速生成 wavpub 试点 manifest（与 CSEMOTIONS Wave1 清单文件名区分）。

## 1) 下载包落位

下载并解压后，将数据放到：

- `data/afchat/raw_sources/wavpub_eval/`

建议保留原始目录结构与原始说明文件。

## 2) 填写 provenance

编辑：

- `data/afchat/metadata/wavpub_provenance_internal_test.json`

至少补充：

- `download_time`
- `download_account`
- `agreement_version_or_snapshot`
- `package_name`
- `package_checksum`

## 3) 一键生成 wavpub manifest（500条）

在仓库根目录执行：

```bash
bash scripts/afchat/dataset/run_wavpub_v2_pipeline.sh data/afchat/raw_sources/wavpub_eval 500
```

如果你的下载包自带索引文件（csv/tsv/json/jsonl），可以显式传入：

```bash
bash scripts/afchat/dataset/run_wavpub_v2_pipeline.sh \
  data/afchat/raw_sources/wavpub_eval \
  500 \
  data/afchat/raw_sources/wavpub_eval/your_index_file.csv
```

## 4) 生成产物

- 原始清单：`data/afchat/metadata/wavpub_eval_manifest_raw.jsonl`
- 过滤后清单：`data/afchat/metadata/wavpub_eval_manifest_prefiltered.jsonl`
- 最终500条：`data/afchat/metadata/wavpub_eval_manifest.jsonl`
- 统计报告：`data/afchat/metadata/wavpub_eval_manifest_report.json`

## 5) 注意

- 该流程默认用于内部测试，不对外分发原始音频。
- 如需提升 transcript 命中率，优先提供下载包自带的索引文件给 `--index-file`。
