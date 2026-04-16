# 中文情感音频扩源与 caption 流程

这套流程的目标是把新的中文情感音频来源统一转成 AF-chat 当前可消费的 metadata schema，并尽量避免继续被 AudioSet/Audiobook 风格主导。

**拓源配额与分层（场景 S1–S10 × 情绪 E1–E8、情绪来源 A/B/C）以正式计划为准**：见 [`empathetic_voice_sourcing_plan.md`](empathetic_voice_sourcing_plan.md)，机读配额见 `data/afchat/metadata/sourcing_quota_reference.json`。

## 拓源执行（3000 条试点，Wave 1）

依赖：`pip install datasets`；需要网络拉取 Hugging Face 数据；建议设置 `HF_HOME`（例如仓库根目录下 `.cache/huggingface`）。

**Wave 1** 当前实现从 `AIDC-AI/CSEMOTIONS` 按 E1–E8 比例抽样并写入本地；声学上均为棚录近讲，对应计划中的 **`scene_bucket=S1`**，**`emotion_source=A`**。完整计划中的 **S2–S10** 不会在本波自动覆盖，`empathetic_sourcing_report.json` 中会给出相对计划的**场景缺口**，供后续波次用其它授权源补足。

```bash
HF_HOME="$PWD/.cache/huggingface" ./scripts/afchat/dataset/run_empathetic_sourcing_3000.sh
```

等价写法（可改条数、路径）：

```bash
HF_HOME="$PWD/.cache/huggingface" python scripts/afchat/dataset/build_empathetic_sourcing_manifest.py \
  --total 3000 \
  --output-root data/afchat/raw_sources/empathetic_sourcing_wave1 \
  --output-manifest data/afchat/metadata/empathetic_sourcing_manifest.jsonl \
  --report-json data/afchat/metadata/empathetic_sourcing_report.json
```

- 仅校验配额与缺口、不下载：`--dry-run`
- **分批下载**：多次运行并指定不同的 `--output-root` / `--output-manifest`，每次使用较小的 `--total`，再合并 JSONL（合并时注意 `relative_path` 去重）。

产物：

- `data/afchat/metadata/empathetic_sourcing_manifest.jsonl`
- `data/afchat/metadata/empathetic_sourcing_report.json`

## 多场景拓源（S1–S10，约 3000 条）

**更新（Wave2）**：HF 多场景代理试点质控后**仅保留 S1（CSEMOTIONS）**为合格数据；S2–S10 真实场景改走 **授权/合作采集 + 切分**（电视剧、播客等），调研与合规边界见 **本文「Wave2 真实场景音频拓源调研」** 一节。`multiscene_hf_routing.json` 已为 version 2，S2–S10 的 HF 路由标为弃用说明。

若一次试点需要 **覆盖 S1–S10**（按 `sourcing_quota_reference.json` 的**场景占比**拆分条数，而非仅棚录 S1），使用：

- 路由说明：`data/afchat/metadata/multiscene_hf_routing.json`（**version 2**：S1 仍为 HF；S2–S10 为 Wave2 策略说明，**勿再依赖旧 Nexdata 代理**）
- 依赖：安装 `requirements-sourcing.txt`（含 **`datasets`、`torch`（CPU 即可）、`torchcodec`、`soundfile`**；Nexdata 等集在流式下常无 `audio.bytes`，脚本会用 `Audio(decode=True)` 解码后写 WAV）
- **HF 连通性**：脚本在导入 `datasets` 前会调用 `scripts/afchat/dataset/hf_connectivity.py`（默认镜像 `hf-mirror.com`、下载超时 600s）。直连官方：`HF_USE_MIRROR=0` 或自行设置 `HF_ENDPOINT`。中断后可对同一 manifest 使用 `--resume` 仅补缺口。

```bash
pip install -r requirements-sourcing.txt
HF_HOME="$PWD/.cache/huggingface" ./scripts/afchat/dataset/run_multiscene_sourcing_3000.sh
# 续跑：python scripts/afchat/dataset/build_multiscene_sourcing_manifest.py --total 3000 --resume
```

产物（运行脚本后生成；仓库不再保留一份「多场景试点」副本）：

- 默认写入 `--output-manifest` / `--report-json` 所给路径（与 `run_multiscene_sourcing_3000.sh` 中一致）。

说明：**S1** 仍为 CSEMOTIONS（`emotion_source=A`）；**S2–S10** 多数无细粒度情绪标签，manifest 中默认 **`emotion_primary=E1`、`emotion_source=C`**，后续靠 caption / 人工补情绪。真「影视剧后期声床」级 **S10** 仍需授权剧对白或专用域数据，当前路由为弱代理。

## Wave2 真实场景音频拓源调研（电视剧 / 播客 / 切分）

### 1. 背景与当前结论

- 多场景 HF 代理（Nexdata / minds14 等）已用于试点，**质控上仅 S1（`AIDC-AI/CSEMOTIONS` 棚录情绪句）符合当前产品预期**。
- 仓库已做清理：**仅保留 `scene_bucket=S1` 的 manifest 行与 `clips/S1_csemotions/` 下音频**；S2–S10 目录与对应 manifest 行已删除。
- `data/afchat/metadata/multiscene_hf_routing.json` 已升为 **version 2**：S2–S10 的 HF 代理标为 **`deprecated_hf_proxy`**，并给出 **Wave2 策略说明**（非可执行爬虫子命令）。

### 2. 合规前提（必须先于工程实现）

「自己爬取中文电视剧 / 博客音频」在工程上可行，但**法律与平台协议风险极高**，建议按以下顺序决策：

| 层级 | 说明 |
|------|------|
| **版权** | 影视剧、综艺、多数长视频平台的音轨属于著作权与邻接权保护范围；**未经授权的批量下载与切片**通常不适合作为商业模型训练数据。 |
| **平台服务条款** | 视频网站、播客平台通常禁止绕过技术措施、禁止未授权批量抓取；可能触发封号与合规问题。 |
| **个人信息与肖像** | 街拍、路人对话涉及隐私与肖像权，不宜作为默认采集路径。 |

**推荐优先顺序**：

1. **自有或合作方授权**的剧、播客、访谈音轨（合同范围含模型训练或内部研究）。  
2. **明确 CC / 公有领域 / 平台开放 API 允许下载**的内容（逐条核对许可范围）。  
3. **采购数据**或行业已有的**授权影视/播客语料包**。  
4. 在以上不可行时，再评估**小样本、内部测试、人工逐条确认授权**的试点（并留档）。

本仓库**不提供**绕过版权的爬虫脚本；下文仅描述**在具备权利基础时**的技术管线形态，便于你方与法务、版权方对齐后落地。

### 3. 电视剧片段（目标：贴近 S10 及戏剧化对白）

**内容形态**：对白为主，常伴配乐/音效/混响变化，情绪起伏大。

**推荐数据获取方式（合规优先）**：

- 制片方 / 平台合作提供的 **分轨对白（dialogue stem）** 或 **已脱敏片段**（最佳，噪声可控）。  
- 授权素材库、教育类授权剪辑（需许可条款允许 AI 训练或研究）。  
- 若仅有**整集音轨**：在授权范围内导出音频 → 切分。

**切分流程（技术）**：

1. 统一格式：16 kHz 单声道 WAV（与现有 caption 流水线一致）。  
2. **VAD / 静音检测**（`webrtcvad`、`silero-vad`）或 **基于字幕时间轴**（若有合法字幕文件）对齐切片。  
3. 片段长度：与现有预过滤一致（例如 **5–30 s**），过滤配乐压过人声、纯 BGM 段。  
4. **Manifest**：`scene_bucket=S10`、`source_type=drama_authorized`、`provenance`（剧名/集/时间码/授权编号）、`emotion_source=C` 或人工标注。

### 4. 中文播客 / 音频博客（目标：贴近 S8 长对话、部分 S4/S5）

**内容形态**：口语化强、话轮自然，适合共情与承接训练；声学上接近「访谈/独白」。

**推荐数据获取方式**：

- **RSS 公开音频**且 **许可允许存档与衍生**（常见为 CC 或节目明确声明）。  
- 与主播/机构**签数据使用协议**（研究或内部测试范围写清）。  
- 避免对**付费墙、反爬站点**做未授权批量抓取。

**切分流程**：

1. 按集下载 **音频**（非文字爬虫）：优先官方 RSS / 允许接口。  
2. 去片头片尾音乐（规则或简单能量门限）。  
3. VAD 切分为 **5–30 s** clips，保留 **单说话人为主**片段便于 ASR 与情绪描述。  
4. **Manifest**：`scene_bucket=S8`（或按声学再映射到 S4/S5）、`source_type=podcast`、`episode_id`、`clip_id`、`license_spot`。

### 5. 与场景桶 S2–S10 的对应关系（建议）

| 桶 | Wave2 优先内容类型 |
|----|---------------------|
| S2 | 家庭/室内带轻微生活噪声的授权长录音切分 |
| S3 | 授权车内录音、合作脱敏数据 |
| S4 | 职场对谈播客、授权会议（脱敏） |
| S5 | 半开放场所录播、咖啡厅访谈类播客 |
| S6 | 户外步行外录（授权场景） |
| S7 | 地铁/站台等**授权**纪实音轨或合作采集 |
| S8 | 中文播客 / 访谈（RSS 与许可优先） |
| S9 | 双人广播剧、访谈、多说话人播客（带轮次） |
| S10 | **授权**电视剧对白轨或对白 stem |

情绪标签：除另行采购带标注数据外，默认 **`emotion_source=C`**，走现有 `gpt_generation_caption.py` 的 emotion-aware 模式并做人审抽检。

### 6. 建议的工程交付物（下一迭代）

1. **`wave2_clip_manifest_template.jsonl`**：字段包含 `audio_path`、`scene_bucket`、`source_type`、`license_ref`、`start_sec`、`end_sec`、`provenance`。  
2. **切分脚本**（独立仓库或 `scripts/afchat/dataset/`）：输入整段音频 + 可选字幕时间码 → 输出 clips + manifest（**不包含**无授权源的爬虫 URL 列表）。  
3. **法务 checklist 一页纸**：每条来源一条记录（授权范围、期限、是否允许模型训练）。

**研究语料补充（MCAE-SPPS）**：OSF 公开中文情绪语音的路径、续传与快照见 **`docs/research_corpora_inventory.md`** §4；与电视剧/播客 Wave2 **不是**同一路线。

#### 本节前身的修订记录（原独立 `wave2_realscene_sourcing_research.md`）

| 版本 | 日期 | 说明 |
|------|------|------|
| 1 | 2026-04-13 | 初稿：仅 S1 保留后的 Wave2 调研与合规边界 |
| 2 | 2026-04-16 | 增补 MCAE-SPPS 指向（后改由 `research_corpora_inventory.md` 维护细节） |
| 3 | 2026-04-16 | 全文并入 `chinese_emotional_audio_expansion.md`，避免与拓源流程文档分裂 |

## 产物概览

- 数据源池清单：`data/afchat/metadata/chinese_emotional_source_pool.json`
- clip manifest 模板：`data/afchat/metadata/chinese_emotional_clip_manifest_template.jsonl`
- 切片脚本：`scripts/afchat/dataset/cut_chinese_emotional_clips.py`
- 预过滤脚本：`scripts/afchat/dataset/prefilter_chinese_emotional_audio.py`
- metadata audit 脚本：`scripts/afchat/dataset/audit_chinese_emotional_metadata.py`
- pilot 抽样与 QC：`scripts/afchat/dataset/run_chinese_emotional_pilot.py`
- caption 生成脚本：`scripts/afchat/api/gpt_generation_caption.py`

## 统一 schema

下游 AF-chat 生成依赖以下字段：

- `filename`
- `status`
- `meta_data.caption`
- `meta_data.audio_caption`
- `meta_data.transcript`
- `meta_data.speech_characteristics`
- `meta_data.scene_inference`

新的 caption 脚本会在输出前做一次 normalization，尽量确保这五个 `meta_data` 字段都有值。

## 推荐源组合

推荐先混合两类来源：

1. 高精度情感语音
- `EmotionTalk`
- `CSEMOTIONS`
- `EMOVIE`
- `ESD`
- `CASIA`
- `MCAE-SPPS`

2. 自然中文语音
- `ChinesePodcastsDataset`
- `WenetSpeech`
- 已授权的中文播客 / 对谈 / 公开网页音频

## 替代源快速启动

如果 `dataset.wav.pub` 暂时无法访问，可以先用 Hugging Face 上的中文替代源：

- `CSEMOTIONS`：直接可用的中文情感语音
- `EmotionTalk`：更偏对话型情感数据，但音频包较大，可先做 metadata-only 分析

当前仓库已经提供一条替代源脚本：

```bash
HF_HOME="$PWD/.cache/huggingface" .venv/bin/python \
  scripts/afchat/dataset/build_hf_emotional_replacement_manifest.py \
  --target-size 500
```

该命令会：

- 下载并保存 `CSEMOTIONS` 的本地音频样本（默认目录 `data/afchat/raw_sources/hf_emotional_replacement/`）
- 生成 `data/afchat/metadata/hf_emotional_replacement_manifest.jsonl`
- 生成 `data/afchat/metadata/hf_emotional_replacement_report.json`
- 生成 `data/afchat/metadata/emotiontalk_metadata_summary.json`（若脚本运行 EmotionTalk 摘要）

建议先做一个 `500-2000` clip 的 pilot，不要一上来大规模抓取。

## 步骤 1：准备 clip manifest

先整理一个 clip 级 JSONL manifest。可以直接参考：

- `data/afchat/metadata/chinese_emotional_clip_manifest_template.jsonl`

推荐字段：

- `audio_path`：原始音频路径
- `relative_path`：将来写入 metadata 的相对路径 key
- `source_name`
- `license`
- `language`
- `transcript`
- `emotion_label`
- `affect_profile`
- `speech_only`
- `has_speech`
- `music_dominant`
- `background_hint`
- `speaker_id`
- `start_sec`
- `end_sec`

其中 `relative_path` 很关键，因为后续 `merge_captions_to_samples.py` 和 AF-chat 生成都依赖稳定的文件名 key。

## 步骤 2：按 manifest 切片

如果来源是长音频，可以用 manifest 中的 `start_sec` / `end_sec` 做切片：

```bash
python scripts/afchat/dataset/cut_chinese_emotional_clips.py \
  --input-manifest data/afchat/metadata/chinese_emotional_clip_manifest_template.jsonl \
  --output-root data/afchat/raw_sources/chinese_emotional_clips \
  --output-manifest data/afchat/metadata/chinese_emotional_cut_manifest.jsonl \
  --copy-without-segment
```

这个脚本依赖本机 `ffmpeg`。默认会转成 `16k`、单声道 `wav`，更适合后续 API caption。

## 步骤 3：做粗过滤

在送 caption 之前先做一轮 clip 级过滤，减少低价值样本：

```bash
python scripts/afchat/dataset/prefilter_chinese_emotional_audio.py \
  --input-manifest data/afchat/metadata/chinese_emotional_cut_manifest.jsonl \
  --output-manifest data/afchat/metadata/chinese_emotional_prefiltered_manifest.jsonl \
  --rejected-manifest data/afchat/metadata/chinese_emotional_prefiltered_rejected.jsonl \
  --min-duration 5 \
  --max-duration 30 \
  --allow-missing-transcript
```

预过滤会写入 `prefilter` 字段，包含：

- `keep`
- `reasons`
- `duration_sec`
- `transcript_language`
- `transcript_zh_ratio`
- `clip_style`
- `affect_bucket`
- `priority`

建议保留：

- `speech_only`
- `speech_with_scene`

两类都要有，不要只剩 studio 纯人声。

## 步骤 4：生成 caption / metadata

新的 caption 脚本已经支持读取 clip manifest 作为“弱提示”，并且默认启用更适合中文情感音频的 prompt：

```bash
python scripts/afchat/api/gpt_generation_caption.py \
  --input-folder data/afchat/raw_sources/chinese_emotional_clips \
  --output-file data/afchat/metadata/chinese_emotional_metadata.jsonl \
  --source-manifest data/afchat/metadata/chinese_emotional_prefiltered_manifest.jsonl \
  --prompt-mode emotion-aware \
  --backfill-from-manifest \
  --limit 200
```

几个关键变化：

- `transcript` 会尽量保持原始说话语言
- 中文音频会更强约束生成中文 transcript
- `speech_characteristics` 会更关注情绪强度、停顿、呼吸、哭腔、笑意、犹豫等可听见线索
- `scene_inference` 即便信息不足也不会留空

## 步骤 5：审计 metadata

生成完 metadata 后，先用 audit 脚本看 schema 是否稳定：

```bash
python scripts/afchat/dataset/audit_chinese_emotional_metadata.py \
  --input data/afchat/metadata/chinese_emotional_metadata.jsonl \
  --report-json data/afchat/metadata/chinese_emotional_metadata_audit.json \
  --normalized-output data/afchat/metadata/chinese_emotional_metadata_normalized.jsonl
```

它会重点看：

- 是否缺少 `scene_inference`
- `caption` 是否主要为中文
- transcript 是否仍然过度偏英文
- `audio_caption` 是否过于模板化
- 声学线索和场景线索是否太弱

## 步骤 6：抽 pilot 并做 QC

先从预过滤后的 manifest 中抽一个 pilot，再结合 metadata 做质检：

```bash
python scripts/afchat/dataset/run_chinese_emotional_pilot.py \
  --input-manifest data/afchat/metadata/chinese_emotional_prefiltered_manifest.jsonl \
  --output-manifest data/afchat/metadata/chinese_emotional_pilot_manifest.jsonl \
  --report-json data/afchat/metadata/chinese_emotional_pilot_report.json \
  --metadata-file data/afchat/metadata/chinese_emotional_metadata.jsonl \
  --sample-size 500
```

这一步会输出：

- 每个来源抽到了多少
- `affect_bucket` 分布
- `clip_style` 分布
- metadata 命中率
- 声学线索 / 场景线索覆盖情况

## 和 AF-chat 现有流程的衔接

如果新的 metadata 已经稳定，就可以直接接现有流程：

1. 将新的 metadata JSONL 放到 `data/afchat/metadata/`
2. 保证 `filename` / `relative_path` 一致
3. 复用 `scripts/afchat/api/gpt_generation_afchat.py`
4. 如果要充分利用新数据，建议同步刷新 `retrieval_results.json`

否则对话生成时虽然 metadata 换了，但相似音频池仍可能被旧的 AudioSet-like 数据主导。
