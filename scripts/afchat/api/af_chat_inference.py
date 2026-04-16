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

# ✅ 使用本地的日志封装
from local_api_logger import wrap_requests_call, print_recent_calls

# ================= 1. 配置区域 =================

API_KEY = 'sk-12xfP2hJSqWQgA8JkxHTFT8VwqAWtCYKjsfAdpkEKepfEZHP'
API_URL = 'https://az.gptplus5.com/v1/chat/completions'

# 目标模型 (答卷人)
TARGET_MODEL = "gemini-2.5-flash"

REPO_ROOT = Path(__file__).resolve().parents[3]
AFCHAT_DATA_DIR = REPO_ROOT / "data" / "afchat"
AFCHAT_TEST_SET_DIR = AFCHAT_DATA_DIR / "test_sets"
AFCHAT_EVAL_DIR = AFCHAT_DATA_DIR / "eval_outputs"

# 路径配置
INPUT_TEST_SET = str(AFCHAT_TEST_SET_DIR / "af_chat_test_200_GOLD_FINAL.jsonl")
AUDIO_DIR = "/mnt/data1/xyj/dirization/聚类数据/audio_16k_mono"

# 输出：包含了目标模型预测结果的文件
OUTPUT_PREDICTIONS = str(AFCHAT_EVAL_DIR / "eval_predictions_gemini_2.5_flash.jsonl")

MAX_WORKERS = 5

# ================= 2. 目标模型系统提示词 (Style Aligned) =================

# 👑 【核心修改】：强制约束模型风格，使其像 Ground Truth 一样专业且精炼
# 简化后的 Prompt，减少模型的认知负担
# 👑 【核心修改】：强制“零废话”模式 (Zero-Shot Concise Persona)
SYSTEM_PROMPT = """
你是一位专业的音频声学分析专家。
你的目标是**直接、专业、客观**地回答用户关于音频的问题。

### 严格输出规则：
1. **语言**：必须全程使用**中文**回答。
2. **零废话**：不要说“你好”、“我明白了”或“让我们来分析”等客套话。直接开始分析。
3. **无列表**：禁止使用 Markdown 列表（如 1. 2. 3. 或 - ），请使用自然段落。
4. **长度控制**：回答尽量精炼（150字以内），直击要害。
5. **专业术语**：在解释原因时，请使用物理声学术语（如：混响 Reverb、瞬态 Transient、近讲效应 Proximity Effect、底噪 Noise Floor、频段掩蔽 Frequency Masking 等），并保留英文术语括号。
"""
# ================= 3. 核心工具函数 =================

def encode_audio_base64(path):
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode('utf-8')
    except:
        return None


def infer_single_item(item):
    chat_structure = item.get('chat_structure', {})
    if not chat_structure: return item

    # 排序轮次
    try:
        turn_keys = sorted(chat_structure.keys(), key=lambda x: int(x.split()[1]))
    except:
        turn_keys = list(chat_structure.keys())

    # 初始化历史
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }

    predicted_chat = {}

    for turn_key in turn_keys:
        turn_data = chat_structure[turn_key]
        human_data = turn_data.get("Human", {})
        human_text = human_data.get("Text", "")
        audio_str = human_data.get("Audio", "")

        current_user_content = []

        # 挂载音频
        if audio_str:
            files = [f.strip() for f in audio_str.split(',')]
            for f in files:
                if not f: continue
                audio_path = os.path.join(AUDIO_DIR, f)
                b64 = encode_audio_base64(audio_path)
                if b64:
                    current_user_content.append({
                        "type": "input_audio",
                        "input_audio": {"data": b64, "format": "wav"}
                    })

        current_user_content.append({"type": "text", "text": human_text})
        messages.append({"role": "user", "content": current_user_content})

        # 请求参数
        payload = {
            "model": TARGET_MODEL,
            "messages": messages,
            "temperature": 0.4,
            "max_tokens": 1500,  # ⬆️ 再次调大，给足空间
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0
        }

        generated_text = ""
        success = False

        for attempt in range(3):
            try:
                response_data = wrap_requests_call(TARGET_MODEL, API_URL, headers, payload, verify=False)
                if response_data and 'choices' in response_data and len(response_data['choices']) > 0:
                    generated_text = response_data['choices'][0]['message']['content']
                    success = True
                    break
                else:
                    time.sleep(2)
            except:
                time.sleep(2)

        if not success: generated_text = "[API ERROR]"

        messages.append({"role": "assistant", "content": generated_text})

        predicted_chat[turn_key] = {
            "Human": human_data,
            "Target_Model_AI": {"Text": generated_text},
            "Ground_Truth_AI": turn_data.get("AI", {})
        }

        if not success: break

    item['predicted_chat'] = predicted_chat
    return item


# ================= 4. 主程序 =================

def main():
    print(f"🚀 开始让目标模型 ({TARGET_MODEL}) 进行多轮答题 (Concise Mode)...")
    os.makedirs(AFCHAT_EVAL_DIR, exist_ok=True)

    candidates = []
    if os.path.exists(INPUT_TEST_SET):
        with open(INPUT_TEST_SET, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    candidates.append(json.loads(line))
                except:
                    pass
    else:
        print(f"❌ 找不到测试集文件")
        return

    # 试跑逻辑
    print(f"🧪 正在试跑第 1 条数据...")
    test_item = candidates[0]
    result = infer_single_item(test_item)

    if not result:
        print("\n❌ 试跑失败！")
        return
    else:
        print(f"✅ 试跑成功！")
        turn_1_ans = result['predicted_chat'].get('Turn 1', {}).get('Target_Model_AI', {}).get('Text', '')
        print(f"🤖 目标模型 Turn 1 回答预览 (应更精炼):\n{turn_1_ans}\n")
        print("开始全量跑测...")

    write_lock = Lock()
    with open(OUTPUT_PREDICTIONS, 'w', encoding='utf-8') as f:
        pass

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(infer_single_item, item): item['id'] for item in candidates[1:]}

        with write_lock:
            with open(OUTPUT_PREDICTIONS, 'a', encoding='utf-8') as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

        for fut in tqdm(as_completed(futures), total=len(candidates) - 1):
            res = fut.result()
            if res:
                with write_lock:
                    with open(OUTPUT_PREDICTIONS, 'a', encoding='utf-8') as f_out:
                        f_out.write(json.dumps(res, ensure_ascii=False) + "\n")

    print(f"✅ 完成。结果已保存至: {OUTPUT_PREDICTIONS}")


if __name__ == "__main__":
    main()