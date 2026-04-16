# 研究语料清单（Research Corpora Inventory）

本文档汇总仓库内 **研究向音频语料** 的注册情况：其中 **§2 主表**为当前已接入统一管线（`research_corpora_five_manifest.jsonl`）的**五套全量**统计；**§5** 起可陆续增加 **尚未进该 manifest** 的补充语料（如 OSF 镜像），便于后续查阅新增数据时**只需改本文件**，而不必再改文件名。

- **统计口径**：主表切片数与时长来自 `data/afchat/metadata/research_corpora_duration_stats.json`（由 `convert_corpus_to_wav_and_duration.py` 对 `research_corpora_wav_duration.jsonl` 聚合）。
- **字段口径**：主表各行由 `scripts/afchat/dataset/build_research_corpora_five_manifest.py` 写入；`emotion_source` 含义见 [`empathetic_voice_sourcing_plan.md`](empathetic_voice_sourcing_plan.md)（A/B/C 分级）。

**更新时间**：主表数字 — 2026-04-10（与当前 `research_corpora_duration_stats.json` 一致；若重跑 WAV 统计请同步更新）；**MCAE-SPPS 快照** — 2026-04-16；**场景与计划对齐** — 2026-04-16：`M3ED` 在 manifest 与 `build_research_corpora_five_manifest.py` 中均为 **`S10`**，与 [`empathetic_voice_sourcing_plan.md`](empathetic_voice_sourcing_plan.md) §2 一致。

### 扩展新语料时

- **已接入 `research_corpora_five_manifest.jsonl`**：在 **§2 主表**增行，并更新合计；按需补充 §3–§4 与 §5 对应小节。  
- **仅本地镜像 / 未进五语料 manifest**：在 **§5** 增加 `### 语料名` 子节（可参考 MCAE-SPPS），**勿计入** §2 合计。  
- 机读路径仍以 **§6** 为准；若新增独立 manifest，在 §6 表中加一行。

---

## 1. 文档与场景编码的相依关系（查阅顺序）

`S1–S10` 的**定义**只存在于 [`empathetic_voice_sourcing_plan.md`](empathetic_voice_sourcing_plan.md) **§2**；本清单与构建脚本均**引用**该定义，不在此另起一套语义。

| 顺序 | 文档 / 产物 | 作用 |
|------|-------------|------|
| 1 | [`empathetic_voice_sourcing_plan.md`](empathetic_voice_sourcing_plan.md) **§2** | 定义 `S1–S10` 的场景类型与占比（拓源基线）。 |
| 2 | **本文** §2–§3 | 五套研究语料与 `scene_bucket` 的对应表；[`empathetic_voice_sourcing_plan.md`](empathetic_voice_sourcing_plan.md) §2 末尾亦指向本文。 |
| 3 | `scripts/afchat/dataset/build_research_corpora_five_manifest.py` | 生成 `research_corpora_five_manifest.jsonl` 时写入的 `scene_bucket`（须与 §2 一致）。 |
| 4 | `data/afchat/metadata/research_corpora_wav_duration.jsonl` | 在 manifest 上增加 `duration_sec`；`scene_bucket` 与 manifest 同源。 |

---

## 2. 总览（当前五套统一管线全量）

| 语料 ID | 数据类型（简述） | manifest `scene_bucket` | 与 [`empathetic_voice_sourcing_plan.md`](empathetic_voice_sourcing_plan.md) **§2** 的对应 | 情绪标签 | `emotion_source` | 切片数 | 总时长 (h) | 均值时长 (s) |
|---------|------------------|---------------------------|----------------------------------------------------------------------------------------|----------|------------------|--------|------------|--------------|
| **ESD** | 中文录音室情感句（句级类目） | **S1** | **S1 室内安静私密** | 有（文件夹类目） | A | 35,000 | ~29.07 | ~2.99 |
| **M3ED** | 影视剧对白音频切片 | **S10** | **S10 电视剧 / 网剧对白场景** | manifest 中为空，**需对齐官方标注** | C | 24,455 | ~9.83 | ~1.45 |
| **EmotionTalk** | 对话棚录 WAV + 侧车 JSON | **S1** | **S1 室内安静私密** | 有（JSON `emotion_result` 等） | A | 19,250 | ~23.60 | ~4.41 |
| **CH-SIMS-v2** | 多模态短视频片段（MP4，转 WAV 用于声学） | **S4** | 计划 **S4** 为 **办公室 / 工位**；本数据集为室内短视频/节目/对谈等**混合场景**，manifest 用 **S4** 作**粗归类**，**不**表示每条均为工位声学 | 有（离散 `annotation` + 回归 `label` / TAV） | A | 5,123 | ~5.04 | ~3.54 |
| **CSEMOTIONS** | Hub parquet 解码导出的棚录 WAV | **S1** | **S1 室内安静私密**（棚录情绪句） | 有（文件名/说话人路径推断类目） | A | 4,160 | ~10.20 | ~8.83 |
| **合计** | — | — | — | — | — | **87,988** | **~77.75** | — |

---

## 3. 场景桶速查（计划原文 + 本清单占用）

下列「场景类型」摘自 [`empathetic_voice_sourcing_plan.md`](empathetic_voice_sourcing_plan.md) **§2**：

| 编码 | 场景类型（计划） | 本五套语料 |
|------|------------------|------------|
| **S1** | 室内安静私密 | ESD、EmotionTalk、CSEMOTIONS |
| **S2** | 室内轻度生活声（远处电视、走动、厨房等） | 主表五套**未**单独占用 |
| **S3** | 通勤 / 车内 | — |
| **S4** | 办公室 / 工位 | CH-SIMS-v2（粗归类，见 §2 表） |
| **S5** | 咖啡厅 / 半开放室内 | — |
| **S6** | 户外步行 / 街道 | — |
| **S7** | 公共交通 / 强嘈杂 | — |
| **S8** | 播客 / 长对话访谈感（授权） | — |
| **S9** | 双人 / 多人对话片段 | — |
| **S10** | 电视剧 / 网剧对白场景 | **M3ED** |

---

## 4. 情绪标签说明（是否「待补」）

| 语料 | 标签情况 | 备注 |
|------|----------|------|
| **ESD** | **已有** | `emotion_label` 为父文件夹情绪类目（如 Happy）；无转写。 |
| **M3ED** | **manifest 内待对齐** | 构建脚本中 `emotion_label` 为 `null`，`emotion_source=C`；`background_hint` 说明需对齐官方标注表。 |
| **EmotionTalk** | **已有**（侧车 JSON） | 存在对应 `Audio/json/...json` 时写入 `transcript`、`emotion_label`、`speaker_id`。 |
| **CH-SIMS-v2** | **已有** | `annotation`、效价/唤醒等回归列（`label`、`label_T`/`label_A`/`label_V`）；声学自 MP4 经 ffmpeg 转 16 kHz mono WAV。 |
| **CSEMOTIONS** | **已有** | 自 Hub 元数据导出；导出 WAV 文件名中含说话人/情绪片段，manifest 中 `emotion_label` 由 stem 解析。 |

---

## 5. 各语料补充信息

### ESD（Emotion Speech Dataset）

- **许可**（manifest 内）：`research_use_sign_license`（以数据集官方要求为准）。
- **声学**：原生 WAV；清单中 `wav_path` 与源路径一致（`native_wav`）。

### M3ED

- **许可**：`research_ACL2022_check_github`。
- **`scene_bucket`**：**`S10`**（与 [`empathetic_voice_sourcing_plan.md`](empathetic_voice_sourcing_plan.md) **§2**「电视剧 / 网剧对白场景」一致）。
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

### MCAE-SPPS（补充；未纳入五语料 manifest）

**MCAE-SPPS**（Multimodal Chinese Affective and Emotional Speech with Phoneme-level Prosody and Semantic labels）为 OSF 公开研究语料，与主表五套**分开存放**；待后续决定场景桶、`emotion_source` 与 manifest 字段后再纳入统一管线。

| 项 | 说明 |
|----|------|
| **公开页** | [https://osf.io/9jyzc/](https://osf.io/9jyzc/) |
| **DOI** | `10.17605/OSF.IO/9JYZC` |
| **本地目录** | `data/afchat/raw_sources/mcae_spps/`（递归镜像 OSF `osfstorage` 结构） |
| **续传下载** | `scripts/afchat/dataset/download_mcae_spps_osf.py`；已存在且与 OSF 元数据**字节大小一致**的文件会跳过；终端出现 `DONE {...}` 表示本轮递归结束。 |
| **标签与场景（暂定）** | 情绪子文件夹名（如 `Fear`、`Happiness`）可作弱先验；正式进 manifest 前建议按论文/Readme 对齐类目与 **`emotion_source`**。 |

**本地快照（2026-04-16）**：约 **130 MB**，约 **1182** 个文件；顶层可见 **`Fear/`**、**`Happiness/`** 与 **`Files description_sentence corpus.txt`**。OSF 上通常另有其它情绪目录及 zip，**是否已全盘到齐以脚本的 `DONE` 行为准**；中断后可重复执行同一命令续传。

---

## 6. 机读文件索引

| 用途 | 路径 |
|------|------|
| 五语料统一清单 | `data/afchat/metadata/research_corpora_five_manifest.jsonl` |
| WAV 路径 + `duration_sec` | `data/afchat/metadata/research_corpora_wav_duration.jsonl` |
| 分语料时长聚合 | `data/afchat/metadata/research_corpora_duration_stats.json` |
| 构建脚本 | `scripts/afchat/dataset/build_research_corpora_five_manifest.py` |
| WAV 与时长 | `scripts/afchat/dataset/convert_corpus_to_wav_and_duration.py` |

---

## 7. 与「共情拓源 Wave1」清单的区别

`data/afchat/metadata/empathetic_sourcing_manifest.jsonl` 是另一条 **按配额抽样** 的共情拓源产物，**不是**主表五语料的全量；**§2 主表**仅覆盖五条研究语料全量注册与统计。**§5** 中的 MCAE-SPPS 为 OSF 补充语料说明，**未计入**主表切片数与时长。
