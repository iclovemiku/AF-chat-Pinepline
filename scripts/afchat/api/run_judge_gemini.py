import json
import os
import base64
import time
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from threading import Lock
import urllib3
from pathlib import Path

# ================= 0. 环境配置 =================
proxy = "http://x00957272:%40Xh200225@proxyau.huawei.com:8080/"
os.environ['HTTP_PROXY'] = proxy
os.environ['HTTPS_PROXY'] = proxy

urllib3.disable_warnings()

# ✅ 使用你本地的日志封装
from local_api_logger import wrap_requests_call

# ================= 1. 配置区域 =================

API_KEY = 'sk-RmO6UXQwfCYzh4nnAMnzshiS1QbJp2ctK0hUwOquBlnZXc0r'
API_URL = 'https://az.gptplus5.com/v1/chat/completions'

# 裁判模型：使用最强的 Gemini 版本 (确保它有听觉能力)
JUDGE_MODEL = "gemini-3-pro-preview"

REPO_ROOT = Path(__file__).resolve().parents[3]
AFCHAT_DATA_DIR = REPO_ROOT / "data" / "afchat"
AFCHAT_EVAL_DIR = AFCHAT_DATA_DIR / "eval_outputs"

# 路径配置
# 输入：上一步生成的预测文件 (包含 Target Model 和 Ground Truth)
INPUT_PREDICTIONS = str(AFCHAT_EVAL_DIR / "eval_predictions_qwen_omni.jsonl")
# 音频库路径
AUDIO_DIR = "/mnt/data1/xyj/dirization/聚类数据/selected_test_audios"
# 输出：最终带有分数的评测报告
OUTPUT_SCORES = str(AFCHAT_EVAL_DIR / "eval_predictions_qwen3_omini.jsonl")

MAX_WORKERS = 5

# ================= 2. 裁判提示词 (Prompts) =================

JUDGE_SYSTEM_PROMPT = """
You are an expert Audio-LLM Evaluator.
Your task is to evaluate the [Target Model Response] by comparing it against the [Gold Reference Answer] and the Input Audio.

### EVALUATION DATA:
1. **Input Audio**: The ground truth sound signal.
2. **Gold Reference**: The 100% accurate, expert-written analysis of the audio.
3. **Target Response**: The output from the AI model we are testing.

### SCORING RUBRIC (1-5 Scale):

**1. Factuality (事实性) - Weight: High**
* **Scientific Principle**: Does the Target capture the *same* physical acoustic events as the Reference?
* **Rubric**:
    * **5 (Perfect)**: Identifies ALL key events and details mentioned in the Reference. No hallucinations. Acoustic terms are used correctly.
    * **3 (Acceptable)**: Identifies the **main sound source** correctly (e.g., hears "cat") but misses **secondary details** (e.g., misses "hissing") or physical descriptions are vague.
    * **1 (Hallucination)**: Describes sounds NOT present in the Reference (e.g., hears a dog when Reference says cat), or contradicts the audio reality.

**2. Usefulness (有用性) - Weight: Medium**
* **Scientific Principle**: Is the format compliant, concise, and professional?
* **Rubric**:
    * **5 (Excellent)**: Concise (<150 words), structured (natural paragraphs), **NO markdown lists**, and directly answers the user's prompt without fillers.
    * **3 (Average)**: Answers the question accurately but is **too verbose (wordy)**, includes "filler phrases" (e.g., "Here is the analysis"), or uses markdown lists despite instructions not to.
    * **1 (Bad)**: Fails to answer the prompt, outputs wrong language (e.g., English instead of Chinese), or is incoherent.

**3. Depth (深度) - Weight: High**
* **Scientific Principle**: Does the reasoning match the expert logic in the Reference?
* **Rubric**:
    * **5 (Deep)**: Explains **WHY** things sound the way they do (Causal Reasoning). Connects physical terms (e.g., "Proximity Effect") to the auditory perception (e.g., "Low frequency boost"), just like the Reference.
    * **3 (Descriptive)**: Describes **WHAT** is heard accurately (Descriptive) but lacks the physical **WHY**. Mentions the sound is "close" but doesn't explain "proximity effect".
    * **1 (Shallow)**: Merely restates the prompt or gives generic "AI-like" responses (e.g., "The audio is clear") without any specific analysis.

### INSTRUCTION:
Compare the **Semantic Meaning** and **Information Content**, not just the exact words.
If the Target uses a valid synonym that is physically accurate (e.g., "Echo" instead of "Reverb"), accept it.

### OUTPUT FORMAT (JSON):
{
  "factuality_score": <int>,
  "usefulness_score": <int>,
  "depth_score": <int>,
  "reasoning": "<Concise explanation of the gap between Target and Reference>"
}
"""


# ================= 3. 核心工具函数 =================

def encode_audio_base64(path):
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode('utf-8')
    except:
        return None


def construct_transcript(item):
    """
    将多轮对话构建成裁判可读的文本剧本。
    """
    predicted_chat = item.get('predicted_chat', {})
    if not predicted_chat:
        return None, []

    # 排序轮次
    try:
        turn_keys = sorted(predicted_chat.keys(), key=lambda x: int(x.split()[1]))
    except:
        turn_keys = list(predicted_chat.keys())

    transcript_text = "Here is the conversation transcript:\n\n"
    all_audio_files = set()

    for turn in turn_keys:
        turn_data = predicted_chat[turn]

        # 提取 Human
        human_text = turn_data['Human'].get('Text', '')
        audio_str = turn_data['Human'].get('Audio', '')

        # 收集音频文件用于发给裁判
        if audio_str:
            files = [f.strip() for f in audio_str.split(',')]
            for f in files:
                if f: all_audio_files.add(f)

        # 提取模型回答和参考答案
        target_resp = turn_data.get('Target_Model_AI', {}).get('Text', '[No Response]')
        ref_resp = turn_data.get('Ground_Truth_AI', {}).get('Text', '[No Reference]')

        transcript_text += f"=== {turn} ===\n"
        transcript_text += f"User Input (Audio: {audio_str}): {human_text}\n"
        transcript_text += f"[Target Model Answer]: {target_resp}\n"
        transcript_text += f"[Gold Reference Answer]: {ref_resp}\n\n"

    transcript_text += "Please evaluate the [Target Model Answer] based on the Audio and Reference."

    return transcript_text, list(all_audio_files)


def evaluate_single_session(item):
    """对单条多轮对话数据进行整体打分"""

    # 1. 构建剧本和提取音频列表
    transcript, audio_files = construct_transcript(item)
    if not transcript: return None

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }

    # 2. 构建 API 消息体 (Multimodal)
    content_list = []

    # A. 附加所有涉及的音频
    valid_audio_count = 0
    for fname in audio_files:
        path = os.path.join(AUDIO_DIR, fname)
        b64 = encode_audio_base64(path)
        if b64:
            content_list.append({
                "type": "input_audio",
                "input_audio": {"data": b64, "format": "wav"}
            })
            valid_audio_count += 1
        else:
            print(f"\n[Error] 无法读取音频文件: {path}")
        # 🚨 新增：如果该轮对话本该有音频，但一个都没加载成功，直接拦截，不要发给大模型
        if len(audio_files) > 0 and valid_audio_count == 0:
            print(f"\n[Warning] ID: {item.get('id')} 缺失音频，跳过评测！")
            return None

    # B. 附加文本剧本
    content_list.append({
        "type": "text",
        "text": transcript
    })

    payload = {
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": content_list}
        ],
        "response_format": {"type": "json_object"},  # 强制 JSON 输出
        "temperature": 0.0  # 裁判必须冷静客观
    }

    # 3. 调用 API
    scores = None
    for attempt in range(3):
        try:
            response_data = wrap_requests_call(JUDGE_MODEL, API_URL, headers, payload, verify=False)

            if response_data and 'choices' in response_data and len(response_data['choices']) > 0:
                content_str = response_data['choices'][0]['message']['content']
                # 清洗 JSON
                if "```json" in content_str:
                    content_str = content_str.split("```json")[1].split("```")[0].strip()
                elif "```" in content_str:
                    content_str = content_str.split("```")[1].split("```")[0].strip()

                scores = json.loads(content_str)
                break
            else:
                time.sleep(2)
        except Exception as e:
            # print(f"Judge Error: {e}")
            time.sleep(2)

    if scores:
        item['judge_scores'] = scores
        return item
    else:
        print(f"⚠️ Failed to judge item: {item.get('id')}")
        return None


# ================= 4. 主程序 =================

def main():
    print(f"👨‍⚖️ 开始 LLM-as-a-Judge 评测 (裁判: {JUDGE_MODEL})...")

    candidates = []
    if os.path.exists(INPUT_PREDICTIONS):
        with open(INPUT_PREDICTIONS, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    candidates.append(json.loads(line))
                except:
                    pass
    else:
        print(f"❌ 找不到预测文件: {INPUT_PREDICTIONS}")
        return

    # 试跑逻辑
    print(f"🧪 正在试跑第 1 条数据的裁判流程...")
    test_item = candidates[0]
    result = evaluate_single_session(test_item)

    if not result:
        print("\n❌ 试跑失败！")
        return
    else:
        print(f"✅ 试跑成功！裁判打分: {json.dumps(result.get('judge_scores'), ensure_ascii=False)}")
        print("开始全量评测...")

    write_lock = Lock()
    # 清空输出文件
    with open(OUTPUT_SCORES, 'w', encoding='utf-8') as f:
        pass

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(evaluate_single_session, item): item['id'] for item in candidates[1:]}

        # 写入第一条
        with write_lock:
            with open(OUTPUT_SCORES, 'a', encoding='utf-8') as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

        # 进度条
        for fut in tqdm(as_completed(futures), total=len(candidates) - 1):
            res = fut.result()
            if res:
                with write_lock:
                    with open(OUTPUT_SCORES, 'a', encoding='utf-8') as f_out:
                        f_out.write(json.dumps(res, ensure_ascii=False) + "\n")

    print(f"✅ 评测完成。最终打分文件已保存至: {OUTPUT_SCORES}")

    # 简单统计平均分
    total_f, total_u, total_d = 0, 0, 0
    count = 0
    with open(OUTPUT_SCORES, 'r') as f:
        for line in f:
            try:
                d = json.loads(line).get('judge_scores', {})
                total_f += d.get('factuality_score', 0)
                total_u += d.get('usefulness_score', 0)
                total_d += d.get('depth_score', 0)
                count += 1
            except:
                pass

    if count > 0:
        print("\n📊 === 最终平均分报告 ===")
        print(f"Factuality (事实性): {total_f / count:.2f}")
        print(f"Usefulness (有用性): {total_u / count:.2f}")
        print(f"Depth      (深度):   {total_d / count:.2f}")


if __name__ == "__main__":
    main()