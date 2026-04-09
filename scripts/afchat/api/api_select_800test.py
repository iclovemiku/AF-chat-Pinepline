import json
import os
import base64
import time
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

# ✅ 【关键】使用你本地的日志封装
from local_api_logger import wrap_requests_call, print_recent_calls

# ================= 1. 配置区域 =================

API_KEY = 'sk-12xfP2hJSqWQgA8JkxHTFT8VwqAWtCYKjsfAdpkEKepfEZHP'
API_URL = 'https://az.gptplus5.com/v1/chat/completions'

# 使用 Gemini 1.5 Pro (听力最强模型)
MODEL_NAME = "gemini-3-pro-preview"

REPO_ROOT = Path(__file__).resolve().parents[3]
AFCHAT_TEST_SET_DIR = REPO_ROOT / "data" / "afchat" / "test_sets"

# 路径配置
# 输入：之前的 800 条候选集
INPUT_CANDIDATES = str(AFCHAT_TEST_SET_DIR / "test_set_candidates_800_balanced.jsonl")
# 音频库路径
AUDIO_DIR = "/mnt/data1/xyj/dirization/聚类数据/audio_16k_mono"
# 输出：带有评分结果的文件
OUTPUT_VERIFIED = str(AFCHAT_TEST_SET_DIR / "af_chat_test_200_gemini_verified_strict.jsonl")

MAX_WORKERS = 5  # 并发数

# ================= 2. 裁判提示词 (SOTA 级标准) =================

JUDGE_PROMPT = """
You are a **Strict Audio Quality Assurance Auditor** for a state-of-the-art Audio-LLM dataset (Audio Flamingo).
Your task is to **Listen** to the provided audio clip(s) and **Evaluate** the generated dialogue based on three specific dimensions.

You must be critical. Do not give high scores easily.

### 1. Factuality (事实性) - "Is it accurate?"
**Definition**: Is the AI's response faithful to the actual audio reality? Are there hallucinations? Is the acoustic physics correct?
- **Score 5 (Perfect)**: Perfectly matches the audio events and transcript. Acoustic terms (e.g., Reverb, Clipping, Noise Floor) are used with physical accuracy.
- **Score 3 (Acceptable)**: Mostly accurate, but includes some unverifiable minor inferences.
- **Score 1 (Fail)**: Severe hallucinations (e.g., describing sounds NOT present; stating it's outdoors when it's clearly indoors; confusing high/low frequencies).

### 2. Usefulness (有用性) - "Is it well-structured?"
**Definition**: Does it follow instructions? Is the format correct? Does it address the user's intent?
- **Score 5 (Perfect)**: Strictly follows the **3-to-5 Turn** structure. Multi-audios are comma-separated. The dialogue flow is natural.
- **Score 3 (Acceptable)**: Answers the question but is slightly verbose, or dumps too much information in Turn 1.
- **Score 1 (Fail)**: JSON format error, off-topic, or Human/AI role reversal.

### 3. Depth (深度) - "Is it insightful?"
**Definition**: Is the reasoning chain complex? Does it offer insights beyond surface-level description?
- **Score 5 (Deep)**: Performs deep causal reasoning (e.g., "The low frequency is thick due to the Proximity Effect"). Connects **Plot/Content** with **Acoustics**.
- **Score 3 (Surface)**: Simple descriptions ("The sound is loud") without explaining *why*.
- **Score 1 (Shallow)**: Repetitive, robotic, or merely restates the metadata.

### Output Format (JSON Only)
{
  "factuality_score": <1-5>,
  "usefulness_score": <1-5>,
  "depth_score": <1-5>,
  "reason": "<Critical explanation. Point out specific hallucinations or logic gaps.>"
}
"""


# ================= 3. 核心工具函数 =================

def encode_audio_base64(path):
    """读取音频并转 Base64"""
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode('utf-8')
    except:
        return None


def call_gemini_judge(audio_paths, dialogue_json):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }

    # 1. 构造 Prompt 文本
    dialogue_str = json.dumps(dialogue_json, indent=2, ensure_ascii=False)

    content_list = []
    content_list.append({
        "type": "text",
        "text": f"Please verify this dialogue against the audio:\n\n{dialogue_str}"
    })

    # 2. 构造音频附件 (使用 input_audio 格式)
    valid_audio_count = 0
    for path in audio_paths:
        b64 = encode_audio_base64(path)
        if b64:
            content_list.append({
                "type": "input_audio",
                "input_audio": {
                    "data": b64,
                    "format": "wav"
                }
            })
            valid_audio_count += 1

    if valid_audio_count == 0:
        return None  # 无音频无法验证

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": content_list}
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.0  # 零温度保证客观
    }

    # 3. 发送请求 (适配 local_api_logger 返回字典的情况)
    for attempt in range(3):
        try:
            # 调用你的封装函数，它返回的是 dict
            response_data = wrap_requests_call(MODEL_NAME, API_URL, headers, payload, verify=False)

            if not response_data:
                time.sleep(2)
                continue

            # 直接检查字典内容
            if 'choices' in response_data and len(response_data['choices']) > 0:
                content_str = response_data['choices'][0]['message']['content']

                # 清洗 JSON 字符串 (防止 Markdown 标记)
                if "```json" in content_str:
                    content_str = content_str.split("```json")[1].split("```")[0].strip()
                elif "```" in content_str:
                    content_str = content_str.split("```")[1].split("```")[0].strip()

                return json.loads(content_str)
            else:
                # 如果返回了错误信息字典
                if 'error' in response_data:
                    print(f"⚠️ API Error: {response_data['error']}")
                else:
                    print(f"⚠️ Unknown Response: {str(response_data)[:100]}")
                time.sleep(2)

        except Exception as e:
            print(f"⚠️ Parsing/Request Error: {e}")
            time.sleep(2)

    return None


def verify_single_item(item):
    chat = item.get('chat_structure', {})

    # 提取音频文件逻辑
    audio_files = set()
    if 'id' in item: audio_files.add(item['id'])

    for turn in chat.values():
        if "Human" in turn and "Audio" in turn["Human"]:
            raws = turn["Human"]["Audio"].split(',')
            for r in raws: audio_files.add(r.strip())

    valid_paths = []
    for f in audio_files:
        p = os.path.join(AUDIO_DIR, f)
        if os.path.exists(p): valid_paths.append(p)

    if not valid_paths:
        print(f"Skipping {item.get('id')}: Audio not found.")
        return None

    # 调用 API
    scores = call_gemini_judge(valid_paths, chat)

    if scores:
        # 将分数写入 item
        item['verification'] = scores
        return item
    return None


# ================= 4. 主程序 =================

def main():
    print(f"🚀 开始 Gemini 严格验证...")

    candidates = []
    if os.path.exists(INPUT_CANDIDATES):
        with open(INPUT_CANDIDATES, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    candidates.append(json.loads(line))
                except:
                    pass
    else:
        print(f"❌ 找不到输入文件: {INPUT_CANDIDATES}")
        return

    # --- 试跑逻辑 ---
    print(f"🧪 正在试跑第 1 条数据...")
    test_item = candidates[0]
    result = verify_single_item(test_item)

    if not result:
        print("\n❌ 试跑失败！请检查 API 兼容性或音频路径。")
        return
    else:
        print(f"✅ 试跑成功！得分: {json.dumps(result.get('verification'), ensure_ascii=False)}")
        print("开始全量跑...")

    write_lock = Lock()

    # 清空输出文件
    with open(OUTPUT_VERIFIED, 'w', encoding='utf-8') as f:
        pass

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # 提交除第一条外的任务
        futures = {executor.submit(verify_single_item, item): item['id'] for item in candidates[1:]}

        # 写入第一条
        with write_lock:
            with open(OUTPUT_VERIFIED, 'a', encoding='utf-8') as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

        for fut in tqdm(as_completed(futures), total=len(candidates) - 1):
            res = fut.result()
            if res:
                # 实时打印简报
                v = res.get('verification', {})
                # 使用 tqdm.write 防止进度条错乱
                tqdm.write(
                    f"ID: {res['id'][:10]}.. | Fact:{v.get('factuality_score')} Use:{v.get('usefulness_score')} Depth:{v.get('depth_score')}")

                with write_lock:
                    with open(OUTPUT_VERIFIED, 'a', encoding='utf-8') as f_out:
                        f_out.write(json.dumps(res, ensure_ascii=False) + "\n")

    print(f"✅ 全部完成。结果已保存至: {OUTPUT_VERIFIED}")


if __name__ == "__main__":
    main()