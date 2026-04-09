import json
import time
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from threading import Lock
import urllib3
from pathlib import Path

urllib3.disable_warnings()

# ================= 引入本地 API 记录器 =================
from local_api_logger import wrap_requests_call, print_recent_calls

# ================= 0. 环境与代理配置 =================
proxy = "http://x00957272:%40Xh200225@proxyau.huawei.com:8080/"
os.environ['HTTP_PROXY'] = proxy
os.environ['HTTPS_PROXY'] = proxy

# ================= 1. 配置区域 =================

# 建议 Judge 使用推理能力极强的模型，如 gpt-4o 或 claude-3.5-sonnet，这里暂填你原先的模型
API_KEY = 'sk-RmO6UXQwfCYzh4nnAMnzshiS1QbJp2ctK0hUwOquBlnZXc0r'
API_URL = 'https://az.gptplus5.com/v1/chat/completions'
JUDGE_MODEL = "gemini-3.1-pro-preview"
# JUDGE_MODEL = "gpt-4o-2024-11-20"

REPO_ROOT = Path(__file__).resolve().parents[3]
AFCHAT_DATA_DIR = REPO_ROOT / "data" / "afchat"

# 文件路径配置
METADATA_FILE = str(AFCHAT_DATA_DIR / "metadata" / "sis_caps_gemini_pure_2.jsonl")
INPUT_GENERATED_FILE = str(AFCHAT_DATA_DIR / "datasets" / "af_chat_Gemini_Final_Narrative_19_ContentBalanced.jsonl")
OUTPUT_FILTERED_FILE = str(AFCHAT_DATA_DIR / "datasets" / "filtered" / "af_chat_Gemini_HighQuality_Filtered.jsonl")
OUTPUT_REJECTED_FILE = str(AFCHAT_DATA_DIR / "datasets" / "filtered" / "af_chat_Gemini_Rejected.jsonl")

AUDIO_DIR = "/mnt/data1/xyj/dirization/聚类数据/audio_16k_mono"

MAX_WORKERS = 20

# ================= 2. Judge Prompt 模板 =================

JUDGE_SYSTEM_PROMPT = """
# Role: 首席音频数据质量评估官 (Audio-Dialogue Quality Judge)
你是一个顶级的 AI 数据集质检专家，精通声学物理、语音处理，并具备极强的逻辑推理能力。你的任务是评估一段“人类与AI关于音频的多轮对话”是否高质量，并严格过滤掉含有“幻觉（Hallucination）”的低质量数据。

# Evaluation Criteria (评分标准)
请你严格按照以下 4 个维度进行评估，并给出 1-5 分的打分（1分极差，5分完美）：

## 1. 幻觉与事实一致性 (Factuality & Anti-Hallucination) - 核心淘汰项
- 判定依据：AI 的回答必须**严格基于**提供的 Ground Truth Metadata（Caption, Transcript, Scene）。
- 🚫 严重幻觉：捏造了音频中不存在的对话内容、语言种类、或凭空捏造了不存在的背景声音（如音频里没提到下雨，AI却说有雨声）。
- 评分标准：存在任何捏造事实直接 1 分；完美贴合 Metadata、精准引用 Transcript 且没有脑补多余声音得 5 分。

## 2. 剧本契合度 (Scenario Adherence)
- 判定依据：对话氛围和角色设定是否符合指定的 Scenario。
- 评分标准：生硬套用得 1-3 分；自然且沉浸感强得 4-5 分。

## 3. 声学推理深度与准确性 (Reasoning Depth & Acoustic Accuracy)
- 判定依据：AI 是否正确且自然地应用了指定的 Reasoning Strategy。
- 评分标准：如果声学原理解释违反物理常识（例如：把低频噪音说成高频，或错误解释混响），直接扣大分。物理逻辑严密且能结合音频内容得 5 分。

## 4. 格式与对话规则 (Formatting & Rules)
- 判定依据：文本中是否绝对没有出现真实的文件名（如 `abc.wav`）？语言是否自然？

# Output Format (严格输出 JSON)
请先在 "thinking" 字段中一步步写出你的分析过程，然后再给出具体的得分和最终结论。输出必须是合法的 JSON 格式：
{
  "thinking": "你的逐步分析过程...",
  "scores": {
    "factuality_score": 0,
    "scenario_score": 0,
    "reasoning_score": 0,
    "formatting_score": 0
  },
  "final_weighted_score": 0.0,
  "is_hallucinated": false, 
  "decision": "KEEP" // 如果 final_weighted_score >= 4.0 且 is_hallucinated 为 false，则输出 "KEEP"，否则输出 "DISCARD"
}
"""


# ================= 3. 工具函数 =================

def load_metadata():
    print(f"1. Loading Ground Truth Metadata from {METADATA_FILE}...")
    meta_dict = {}
    with open(METADATA_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line)
                if item.get('status') == 'success':
                    meta_dict[item['filename']] = item['meta_data']
            except:
                continue
    return meta_dict


def extract_used_audios(chat_structure):
    """从生成的对话结构中提取所有提及的音频文件名"""
    audios = set()
    for turn_key, turn_val in chat_structure.items():
        human_data = turn_val.get("Human", {})
        audio_str = human_data.get("Audio", "")
        if audio_str:
            # 处理多音频用逗号分隔的情况
            for a in audio_str.split(","):
                a = a.strip()
                if a: audios.add(a)
    return list(audios)


def call_judge_llm(user_prompt, temperature=0.1):
    """调用 LLM 进行裁判，温度设低一点以保证评分的稳定性"""
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}
    payload = {
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": temperature,
        "response_format": {"type": "json_object"}
    }

    for attempt in range(3):
        try:
            # 使用包装器调用 API
            response = wrap_requests_call(JUDGE_MODEL, API_URL, headers, payload, verify=False)

            # --- 修复部分：兼容不同的返回类型 ---

            # 情况 1: 如果你的 wrapper 已经把结果解析成了字典 (dict)
            if isinstance(response, dict):
                if 'choices' in response and len(response['choices']) > 0:
                    content = response['choices'][0]['message']['content']
                    return content
                else:
                    print(f"⚠️ [API Error] Unexpected dict format: {response}")

            # 情况 2: 如果返回的是原始的 requests.Response 对象
            elif hasattr(response, 'status_code'):
                if response.status_code == 200:
                    result = response.json()
                    content = result['choices'][0]['message']['content']
                    return content
                else:
                    print(f"⚠️ [API Error] Status Code: {response.status_code}, Response: {response.text}")

            else:
                print(f"⚠️ [API Error] Unknown response type: {type(response)}")

        except Exception as e:
            print(f"⚠️ [Request Failed] Attempt {attempt + 1}: {e}")
            time.sleep(2)

    return None


# ================= 4. 核心评估逻辑 =================

def evaluate_single_item(item, meta_dict):
    chat_structure = item.get("chat_structure", {})
    scenario = item.get("scenario", "Unknown")
    reasoning_type = item.get("reasoning_type", "Unknown")

    # 1. 提取该对话中用到的所有音频
    used_audios = extract_used_audios(chat_structure)

    # 2. 组装 Ground Truth Metadata
    metadata_formatted = ""
    for audio_file in used_audios:
        if audio_file in meta_dict:
            meta = meta_dict[audio_file]
            metadata_formatted += (
                f"### Audio File: [{audio_file}]\n"
                f"- Scene/Environment: {meta.get('scene_inference', 'N/A')}\n"
                f"- Sound Caption: {meta.get('caption', 'N/A')}\n"
                f"- AudioCaps: {meta.get('audio_caption', 'N/A')}\n"
                f"- Spoken Transcript: {meta.get('transcript', 'N/A')}\n\n"
            )
        else:
            metadata_formatted += f"### Audio File: [{audio_file}]\n- Warning: Metadata not found!\n\n"

    # 3. 构造给 Judge 的 User Prompt
    user_prompt = f"""
# Input Data
- **Target Scenario**: {scenario}
- **Target Reasoning Strategy**: {reasoning_type}

- **Ground Truth Metadata** (基于真实音频提取的内容，以此为准):
{metadata_formatted}

- **Generated Dialogue** (待评估的多轮对话):
{json.dumps(chat_structure, ensure_ascii=False, indent=2)}

请根据 System Prompt 的标准，进行严厉的批判和打分，并输出 JSON 结果。
"""

    # 4. 调用 Judge
    raw_response = call_judge_llm(user_prompt)
    if not raw_response:
        return item, None, "API_FAILED"

    # 5. 解析 Judge 结果
    try:
        clean_content = raw_response
        if "```json" in clean_content:
            clean_content = clean_content.split("```json")[1].split("```")[0].strip()
        elif "```" in clean_content:
            clean_content = clean_content.split("```")[1].split("```")[0].strip()

        judge_result = json.loads(clean_content)

        # 将评判结果融合到原数据中
        item["judge_evaluation"] = judge_result
        decision = judge_result.get("decision", "DISCARD").upper()

        return item, judge_result, decision
    except Exception as e:
        return item, None, "PARSE_ERROR"


# ================= 5. 主程序 =================

def main():
    meta_dict = load_metadata()

    print(f"2. Loading Generated Data from {INPUT_GENERATED_FILE}...")
    tasks = []
    if os.path.exists(INPUT_GENERATED_FILE):
        with open(INPUT_GENERATED_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    tasks.append(json.loads(line))
                except:
                    continue
    else:
        print(f"❌ Cannot find input file: {INPUT_GENERATED_FILE}")
        return

    print(f"🚀 Starting LLM Judge for {len(tasks)} items...")

    write_lock = Lock()
    stats = {"KEEP": 0, "DISCARD": 0, "API_FAILED": 0, "PARSE_ERROR": 0}

    # 清空或初始化输出文件
    os.makedirs(os.path.dirname(OUTPUT_FILTERED_FILE), exist_ok=True)
    open(OUTPUT_FILTERED_FILE, 'w').close()
    open(OUTPUT_REJECTED_FILE, 'w').close()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(evaluate_single_item, item, meta_dict): item for item in tasks}

        for future in tqdm(as_completed(futures), total=len(tasks), desc="Judging"):
            item, judge_result, decision = future.result()

            with write_lock:
                # 记录统计信息
                if decision in stats:
                    stats[decision] += 1
                else:
                    stats[decision] = 1

                # 分流写入
                if decision == "KEEP":
                    with open(OUTPUT_FILTERED_FILE, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                else:
                    with open(OUTPUT_REJECTED_FILE, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("\n🎉 Evaluation Complete!")
    print("=" * 30)
    print(f"✅ Retained (KEEP): {stats.get('KEEP', 0)}")
    print(f"❌ Rejected (DISCARD): {stats.get('DISCARD', 0)}")
    print(f"⚠️ API Failed: {stats.get('API_FAILED', 0)}")
    print(f"⚠️ Parse Errors: {stats.get('PARSE_ERROR', 0)}")
    print("=" * 30)
    print(f"📁 High-quality data saved to: {OUTPUT_FILTERED_FILE}")
    print(f"📁 Rejected data saved to: {OUTPUT_REJECTED_FILE}")

    # 打印 API 消耗日志
    print("\n📊 API Usage Statistics:")
    print_recent_calls()


if __name__ == "__main__":
    main()