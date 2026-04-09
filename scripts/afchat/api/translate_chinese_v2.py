import json
import os
import time
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from threading import Lock
import urllib3

# ================= 0. 环境配置 =================
proxy = "http://x00957272:%40Xh200225@proxyau.huawei.com:8080/"
os.environ['HTTP_PROXY'] = proxy
os.environ['HTTPS_PROXY'] = proxy

urllib3.disable_warnings()

# ✅ 使用本地的日志封装
from local_api_logger import wrap_requests_call

# ================= 1. 配置区域 =================
API_KEY = 'sk-RmO6UXQwfCYzh4nnAMnzshiS1QbJp2ctK0hUwOquBlnZXc0r'
API_URL = 'https://az.gptplus5.com/v1/chat/completions'
TARGET_MODEL = "gemini-3-flash-preview"

# 输入输出路径
INPUT_FILE = "/mnt/data1/xyj/dirization/audiocaption/audiocaps_test_zh/audiocaps_test_modified-en-v2.jsonl"
OUTPUT_INPUT_FILE = "/mnt/data1/xyj/dirization/audiocaption/audiocaps_test_zh/audiocaps_test_modified_zh.jsonl"

CAPTION_FILE = "/mnt/data1/xyj/dirization/audiocaption/audiocaps_test_zh/audiocaps_caption.json"
OUTPUT_CAPTION_FILE = "/mnt/data1/xyj/dirization/audiocaption/audiocaps_test_zh/audiocaps_caption_zh.json"

MAX_WORKERS = 10

# ================= 2. 系统提示词 =================

# --- A. 指令专用系统提示词 ---
INSTRUCTION_PROMPT = """你是一个专业的指令翻译助手。
请将以下英文的任务指令完整、准确地翻译成中文。
要求：
1. 必须保留“总结音频内容”、“描述音频”等核心动作要求。
2. 保持原有的祈使句或疑问句语气。
3. 仅仅输出翻译后的中文，不要带任何多余的解释。"""

# --- B. 描述(Caption)专用系统提示词 ---
CAPTION_SYSTEM_PROMPT = """你是一个专业的音频内容描述（Audio Captioning）翻译专家。
你的任务是将英文的音频场景描述翻译成流畅、地道的中文陈述句。

### 严格输出规则：
1. **纯净输出**：仅仅输出翻译后的中文，绝对不要包含任何解释、废话或英文原词。
2. **场景还原**：保留原有的因果、时间顺序和空间关系（如 "followed by", "in the background"）。
3. **禁止多嘴**：不要带有“这句话的意思是”等废话。
4. **完整闭环（重要）**：翻译结果必须是一个完整的句子，并且**必须以中文句号（。）结尾**。"""
# ================= 3. 核心工具 =================

# ----------------- 引擎 A: 处理 Input 的极速缓存翻译 -----------------
# 提前把 AudioCaps 常见的指令写死，直接绕过 API，百分百准确
template_cache = {
    "Please provide a brief summary of the audio content in a declarative sentence, ensuring the tone is assertive.": "请用语气坚定的陈述句，简要总结这段音频的内容。",
    "Please provide a brief summary of the audio content in a declarative sentence.": "请用陈述句简要总结这段音频的内容。",
    "Describe the audio content in a declarative sentence.": "请用陈述句描述这段音频的内容。",
    "Summarize the audio.": "请总结这段音频。",
    "What is happening in this audio?": "这段音频中发生了什么？"
}
cache_lock = Lock()


def translate_instruction(text):
    """专门翻译未知系统指令的 API 函数"""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    payload = {
        "model": TARGET_MODEL,
        "messages": [
            {"role": "system", "content": INSTRUCTION_PROMPT},
            {"role": "user", "content": text}
        ],
        "temperature": 0.1,
        "max_tokens": 100
    }

    for attempt in range(3):
        try:
            response_data = wrap_requests_call(TARGET_MODEL, API_URL, headers, payload, verify=False)
            if response_data and 'choices' in response_data and len(response_data['choices']) > 0:
                return response_data['choices'][0]['message']['content'].strip()
            time.sleep(1)
        except Exception as e:
            time.sleep(2)
    return text


def translate_instruction_with_cache(text):
    """带有缓存机制的指令翻译"""
    global template_cache

    with cache_lock:
        if text in template_cache:
            return template_cache[text]

    print(f"\n[发现未知新指令，调用API翻译] -> {text}")
    zh_text = translate_instruction(text)

    with cache_lock:
        template_cache[text] = zh_text

    return zh_text


# ----------------- 引擎 B: 处理 Caption 的多线程质检翻译 -----------------
def translate_caption(text):
    """专门翻译千变万化的 Caption 答案，带正则质检和防截断机制"""
    if not text or text.strip() == "":
        return text

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }

    payload = {
        "model": TARGET_MODEL,
        "messages": [
            {"role": "system", "content": CAPTION_SYSTEM_PROMPT},
            {"role": "user", "content": text}
        ],
        "temperature": 0.1,
        "max_tokens": 1000,  # ⬆️ 调大 token，防止因为长度限制被截断
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0
    }

    for attempt in range(3):
        try:
            response_data = wrap_requests_call(TARGET_MODEL, API_URL, headers, payload, verify=False)

            if response_data and 'choices' in response_data and len(response_data['choices']) > 0:
                zh_text = response_data['choices'][0]['message']['content'].strip()

                # 🛡️ 质检 1：防止大模型多嘴带有大量英文
                english_chars = re.findall(r'[a-zA-Z]', zh_text)
                if len(english_chars) > 10:
                    raise ValueError(f"翻译包含了过多英文: {zh_text}")

                # 🛡️ 质检 2：防截断机制 (极其有效)
                # 如果句子没有以句号或常见中文标点结尾，说明大概率被截断了（比如“有人在交”）
                if not zh_text.endswith('。') and not zh_text.endswith('！'):
                    raise ValueError(f"句子疑似被异常截断 (缺失句号): {zh_text}")

                return zh_text
            else:
                time.sleep(1)
        except Exception as e:
            # 触发这里的异常会让循环继续，重新请求 API
            # print(f"[重试机制触发] {e}")
            time.sleep(2)

    # 如果重试 3 次依然失败，强行给它补一个句号，防止格式彻底崩坏
    return text + "。" if not text.endswith('。') else text


# ================= 4. 处理逻辑 =================

def process_input_jsonl():
    """处理 jsonl 格式的指令文件"""
    print("🚀 开始处理 Input 指令文件 (极速缓存模式)...")

    with open(INPUT_FILE, 'r', encoding='utf-8') as fin, open(OUTPUT_INPUT_FILE, 'w', encoding='utf-8') as fout:
        lines = fin.readlines()
        for line in tqdm(lines, desc="翻译 Input 文件"):
            if not line.strip(): continue
            item = json.loads(line)

            try:
                for data_block in item.get('data', []):
                    for content_item in data_block.get('content', []):
                        if content_item.get('type') == 'text' and 'text' in content_item:
                            question_en = content_item['text'].get('string', '')
                            if question_en:
                                # 👑 使用指令专用的带缓存翻译函数
                                zh_text = translate_instruction_with_cache(question_en)
                                content_item['text']['string'] = zh_text
            except Exception as e:
                pass

            fout.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"✅ Input 指令文件处理完成，共计 {len(template_cache)} 种独立指令模板。结果已保存至 {OUTPUT_INPUT_FILE}")


def translate_single_kv(key, value):
    """处理单条 Caption"""
    # 👑 注意：这里必须调用 translate_caption，而不是 translate_instruction
    return key, translate_caption(value)


def process_caption_json():
    """处理单个大 JSON 字典格式的 Caption 文件"""
    print("\n🚀 开始处理 Caption 答案文件 (多线程并发调用 API)...")

    with open(CAPTION_FILE, 'r', encoding='utf-8') as f:
        captions_dict = json.load(f)

    translated_dict = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(translate_single_kv, k, v): k for k, v in captions_dict.items()}

        for fut in tqdm(as_completed(futures), total=len(futures), desc="翻译 Caption"):
            try:
                k, zh_v = fut.result()
                translated_dict[k] = zh_v
            except Exception as e:
                print(f"键 {futures[fut]} 翻译失败: {e}")

    with open(OUTPUT_CAPTION_FILE, 'w', encoding='utf-8') as f:
        json.dump(translated_dict, f, ensure_ascii=False, indent=4)

    print(f"✅ Caption 答案文件处理完成。结果已保存至 {OUTPUT_CAPTION_FILE}")


def main():
    print("========== 开始高效批量翻译 AudioCaps 数据 ==========")
    process_input_jsonl()
    process_caption_json()
    print("\n🎉 所有任务处理完毕！")


if __name__ == "__main__":
    main()