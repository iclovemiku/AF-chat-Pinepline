import json
import base64
import os
import time
import threading
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib3
import requests


# ================= 配置区域 =================

REPO_ROOT = Path(__file__).resolve().parents[3]

INPUT_FOLDER = "/mnt/data1/xyj/dirization/聚类数据/audio_16k_mono"
OUTPUT_FILE = str(REPO_ROOT / "data" / "afchat" / "metadata" / "sis_caps_gemini_pure.jsonl")# ================= 配置区域 =================

INPUT_FOLDER = "/mnt/data1/xyj/dirization/audiocaption/audiocaps_test"
OUTPUT_FILE = str(REPO_ROOT / "data" / "afchat" / "metadata" / "sis_caps_gemini_pure_3.jsonl")

# API 配置
API_URL = 'https://az.gptplus5.com/v1/chat/completions'
API_KEY = 'sk-12xfP2hJSqWQgA8JkxHTFT8VwqAWtCYKjsfAdpkEKepfEZHP'
# MODEL_NAME = "gemini-3-pro-preview"
MODEL_NAME = "gemini-3-pro-preview"

MAX_WORKERS = 20  # 保持较低并发，减少带宽拥堵
MAX_RETRIES = 3  # 【新增】最大重试次数
TEST_MODE = False  # 测试模式
TEST_COUNT = 10  # 测试数量

# 代理配置
proxy = "http://x00957272:%40Xh200225@proxyau.huawei.com:8080/"
os.environ['HTTP_PROXY'] = proxy
os.environ['HTTPS_PROXY'] = proxy
urllib3.disable_warnings()

jsonl_lock = threading.Lock()

# 兼容性处理
try:
    from local_api_logger import wrap_requests_call, print_recent_calls
except ImportError:
    def wrap_requests_call(**kwargs):
        # 允许外部传入 timeout，默认 180s
        timeout_val = kwargs.get('timeout', 1000)
        return requests.post(
            kwargs['url'],
            headers=kwargs['headers'],
            json=kwargs['payload'],
            verify=False,
            timeout=timeout_val
        )


    def print_recent_calls():
        pass

# Prompt
SYSTEM_PROMPT = """你是一位专业的音频与情景分析专家 (Audio Scene Analyst)。
请分析音频并返回严格的 JSON 对象（不要使用 Markdown，不要包含任何其他解释性文字）：

1. "caption": (String) 简体中文。融合描述说话人、内容、环境音。
2. "audio_caption": (String) 简体中文。仅描述背景音和环境。
3. "transcript": (String) 听写逐字稿。如果是噪音或无人声，输出"无"。
4. "speech_characteristics": (String) 简体中文。描述说话人特征。禁止字典格式。
5. "scene_inference": (String) 简体中文。推断物理场景。
"""


# ================= 工具函数 =================

def encode_audio(file_path):
    with open(file_path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')


def extract_json_content(text):
    text = text.strip()
    try:
        return json.loads(text)
    except:
        pass
    match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except:
            pass
    start, end = text.find('{'), text.rfind('}')
    if start != -1 and end != -1:
        try:
            return json.loads(text[start:end + 1])
        except:
            pass
    raise Exception("未找到有效的 JSON 对象")


def load_processed_files():
    processed = set()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if data.get("status") == "success":
                        processed.add(data.get("filename"))
                except:
                    continue
    return processed


# ================= 业务逻辑 (含重试) =================

def process_single_file(full_file_path, root_folder_path):
    relative_path = os.path.relpath(full_file_path, root_folder_path)

    # 1. 准备数据 (只做一次)
    try:
        base64_audio = encode_audio(full_file_path)
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}
        audio_data_uri = f"data:audio/wav;base64,{base64_audio}"

        payload = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": "请分析这段音频。"},
                    {"type": "image_url", "image_url": {"url": audio_data_uri}}
                ]}
            ],
            "temperature": 0.2,
            "max_tokens": 2048
        }
    except Exception as e:
        return f"❌ 文件读取错误: {str(e)}"

    # 2. 重试循环
    last_error = None

    for attempt in range(MAX_RETRIES):
        try:
            # 调用 API，设置 180s 超时
            response = wrap_requests_call(
                model=MODEL_NAME, url=API_URL, headers=headers,
                payload=payload, user="sis_caps_gemini_retry", verify=False,
                timeout=180  # 【关键】增加单次等待时间
            )

            # 解析 HTTP 响应
            if isinstance(response, dict):
                res_json = response
            elif hasattr(response, 'json'):
                try:
                    res_json = response.json()
                except:
                    raise Exception(f"HTTP 响应非 JSON: {response.text[:100]}")
            else:
                res_json = json.loads(response.text)

            if "error" in res_json:
                raise Exception(f"API Error: {res_json['error']}")

            # 提取 JSON
            raw_content = res_json['choices'][0]['message']['content']
            try:
                meta_data = extract_json_content(raw_content)
            except:
                print(f"⚠️ [{relative_path}] 解析失败，原始返回: {raw_content[:50]}...")
                raise Exception("JSON 解析失败")

            # 成功！写入文件
            final_record = {
                "filename": relative_path,
                "status": "success",
                "meta_data": meta_data,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }

            with jsonl_lock:
                with open(OUTPUT_FILE, mode='a', encoding='utf-8') as f:
                    f.write(json.dumps(final_record, ensure_ascii=False) + "\n")

            # 返回成功信息，结束循环
            return f"✅ {meta_data.get('scene_inference', 'OK')[:15]}..."

        except Exception as e:
            last_error = e
            err_msg = str(e)

            # 判断是否是最后一次尝试
            if attempt < MAX_RETRIES - 1:
                # 打印警告并等待
                wait_time = 5 * (attempt + 1)  # 第一次等5s，第二次等10s
                print(f"⚠️ [{relative_path}] 第 {attempt + 1} 次失败 ({err_msg}...) -> {wait_time}秒后重试")
                time.sleep(wait_time)
            else:
                # 最后一次也失败了，不再重试
                pass

    # 3. 彻底失败处理
    error_msg_str = str(last_error)
    if "Read timed out" in error_msg_str:
        error_msg_str = "最终超时 (180s x 3)"

    err_rec = {"filename": relative_path, "status": "error", "error_msg": error_msg_str}
    with jsonl_lock:
        with open(OUTPUT_FILE, mode='a', encoding='utf-8') as f:
            f.write(json.dumps(err_rec, ensure_ascii=False) + "\n")

    return f"❌ 彻底失败: {error_msg_str}"


# ================= 主程序 =================

def main():
    if not os.path.exists(os.path.dirname(OUTPUT_FILE)): os.makedirs(os.path.dirname(OUTPUT_FILE))

    processed = load_processed_files()
    tasks = []

    print("正在直接扫描音频文件...")
    for root, _, files in os.walk(INPUT_FOLDER):
        for file in files:
            if file.lower().endswith(('.wav', '.mp3', '.flac')):
                rel = os.path.relpath(os.path.join(root, file), INPUT_FOLDER)
                if rel not in processed:
                    tasks.append(os.path.join(root, file))

    if TEST_MODE:
        print(f"⚠️ 测试模式: 仅运行前 {TEST_COUNT} 条")
        tasks = tasks[:TEST_COUNT]

    print(f"=== Gemini 任务启动: {len(tasks)} 条 | 模型: {MODEL_NAME} ===")
    print(f"配置: 线程={MAX_WORKERS} | 超时=180s | 重试={MAX_RETRIES}次")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_single_file, p, INPUT_FOLDER): p for p in tasks}
        for i, future in enumerate(as_completed(futures)):
            fname = os.path.basename(futures[future])
            print(f"[{i + 1}/{len(tasks)}] {fname} -> {future.result()}")


if __name__ == "__main__":
    main()