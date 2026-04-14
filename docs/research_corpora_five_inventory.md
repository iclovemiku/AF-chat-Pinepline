# 五大研究语料拓源整理（Research Corpora Five）

本文档汇总仓库内 **五条统一管线**（`research_corpora_five_manifest.jsonl`）的数据类型、场景桶、情绪标签可用性与时长统计，便于后续抽样、caption 与合规审计时快速查阅。

- **统计口径**：切片数与时长来自 `data/afchat/metadata/research_corpora_duration_stats.json`（由 `convert_corpus_to_wav_and_duration.py` 对 `research_corpora_wav_duration.jsonl` 聚合）。
- **字段口径**：各行字段由 `scripts/afchat/dataset/build_research_corpora_five_manifest.py` 写入；`emotion_source` 含义见 [`empathetic_voice_sourcing_plan.md`](empathetic_voice_sourcing_plan.md)（A/B/C 分级）。

**更新时间**：2026-04-10（与当前统计文件一致；若重跑 WAV 统计请同步更新本表中的数字）。

---

## 1. 总览

| 语料 ID | 数据类型（简述） | `scene_bucket` | 情绪标签 | `emotion_source` | 切片数 | 总时长 (h) | 均值时长 (s) |
|---------|------------------|----------------|----------|------------------|--------|------------|--------------|
| **ESD** | 中文录音室情感句（句级类目） | S1 | 有（文件夹类目） | A | 35,000 | ~29.07 | ~2.99 |
| **M3ED** | 影视剧对白音频切片 | S2 | manifest 中为空，**需对齐官方标注** | C | 24,455 | ~9.83 | ~1.45 |
| **EmotionTalk** | 对话棚录 WAV + 侧车 JSON | S1 | 有（JSON `emotion_result` 等） | A | 19,250 | ~23.60 | ~4.41 |
| **CH-SIMS-v2** | 多模态短视频片段（MP4，转 WAV 用于声学） | S4 | 有（离散 `annotation` + 回归 `label` / TAV） | A | 5,123 | ~5.04 | ~3.54 |
| **CSEMOTIONS** | Hub parquet 解码导出的棚录 WAV | S1 | 有（文件名/说话人路径推断类目） | A | 4,160 | ~10.20 | ~8.83 |
| **合计** | — | — | — | — | **87,988** | **~77.75** | — |

---

## 2. 场景桶（与本批语料的对应）

计划中的 `S1–S10` 定义见 [`empathetic_voice_sourcing_plan.md`](empathetic_voice_sourcing_plan.md)。本五套语料实际只用到其中三档：

| 桶 | 含义（摘要） | 本批语料 |
|----|--------------|----------|
| **S1** | 室内安静、近讲、低噪声棚录类 | ESD、EmotionTalk、CSEMOTIONS |
| **S2** | 室内轻度生活声 / 影视剧对白等 | M3ED |
| **S4** | 职场/对谈等多说话人真实场景（计划定义）；本处 CH-SIMS 为**多模态节目/短视频类**对谈与标注 | CH-SIMS-v2 |

---

## 3. 情绪标签说明（是否「待补」）

| 语料 | 标签情况 | 备注 |
|------|----------|------|
| **ESD** | **已有** | `emotion_label` 为父文件夹情绪类目（如 Happy）；无转写。 |
| **M3ED** | **manifest 内待对齐** | 构建脚本中 `emotion_label` 为 `null`，`emotion_source=C`；`background_hint` 说明需对齐官方标注表。 |
| **EmotionTalk** | **已有**（侧车 JSON） | 存在对应 `Audio/json/...json` 时写入 `transcript`、`emotion_label`、`speaker_id`。 |
| **CH-SIMS-v2** | **已有** | `annotation`、效价/唤醒等回归列（`label`、`label_T`/`label_A`/`label_V`）；声学自 MP4 经 ffmpeg 转 16 kHz mono WAV。 |
| **CSEMOTIONS** | **已有** | 自 Hub 元数据导出；导出 WAV 文件名中含说话人/情绪片段，manifest 中 `emotion_label` 由 stem 解析。 |

---

## 4. 各语料补充信息

### ESD（Emotion Speech Dataset）

- **许可**（manifest 内）：`research_use_sign_license`（以数据集官方要求为准）。
- **声学**：原生 WAV；清单中 `wav_path` 与源路径一致（`native_wav`）。

### M3ED

- **许可**：`research_ACL2022_check_github`。
- **声学**：`modality_speech/*.wav`；统计中最短时长为 0 s，建议后续 QC 剔除或修复异常文件。

### EmotionTalk（BAAI/Emotiontalk）

- **许可**：`CC-BY-NC-SA-4.0`。
- **声学**：原生 WAV；元数据来自 `Audio/json`。

### CH-SIMS-v2

- **许可**：`research_check_THUIAR`。
- **模态**：`modality: video_mp4`；统一管线输出中 **CH-SIMS 行** 的 WAV 位于 `data/afchat/raw_sources/research_corpora_wav_export/CH-SIMS-v2_from_mp4/`（`ffmpeg_from_video`）。

### CSEMOTIONS（AIDC-AI/CSEMOTIONS）

- **许可**：`Apache-2.0`。
- **来源**：本地 Hub parquet 解码写入 `research_corpora/csemotions_wav_export/`。

---

## 5. 机读文件索引

| 用途 | 路径 |
|------|------|
| 五语料统一清单 | `data/afchat/metadata/research_corpora_five_manifest.jsonl` |
| WAV 路径 + `duration_sec` | `data/afchat/metadata/research_corpora_wav_duration.jsonl` |
| 分语料时长聚合 | `data/afchat/metadata/research_corpora_duration_stats.json` |
| 构建脚本 | `scripts/afchat/dataset/build_research_corpora_five_manifest.py` |
| WAV 与时长 | `scripts/afchat/dataset/convert_corpus_to_wav_and_duration.py` |

---

## 6. 与「共情拓源 Wave1」清单的区别

`data/afchat/metadata/empathetic_sourcing_manifest.jsonl` 是另一条 **按配额抽样** 的共情拓源产物，**不是**上表五语料的全量；本表仅覆盖五条研究语料全量注册与统计。
