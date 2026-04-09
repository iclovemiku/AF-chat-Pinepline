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

# 文件路径配置
INPUT_FILE = "/mnt/data1/xyj/dirization/audiocaption/AQA_zh/clotho_aqa_input.jsonl"
OUTPUT_INPUT_FILE = "/mnt/data1/xyj/dirization/audiocaption/AQA_zh/clotho_aqa_input_zh.jsonl"

GT_FILE = "/mnt/data1/xyj/dirization/audiocaption/AQA_zh/clotho_aqa_gt.jsonl"
OUTPUT_GT_FILE = "/mnt/data1/xyj/dirization/audiocaption/AQA_zh/clotho_aqa_gt_zh.jsonl"

MAX_WORKERS = 10

# ================= 2. 系统提示词配置 =================

# --- 引擎A：专门翻译提问 (Instruction) 的 Prompt ---
QUESTION_PROMPT = """你是一个专业的英文到中文多模态音频问答(AQA)翻译助手。
你的任务是将英文的音频测试问题翻译成地道、流畅的中文疑问句。
严格输出规则：
1. 必须是完整的疑问句，必须以全角问号“？”结尾。
2. 仅仅输出翻译结果，不要带引号或任何解释。"""

# --- 引擎B：专门翻译简短答案 (Answer) 的 Prompt (👑新增) ---
ANSWER_PROMPT = """你是一个专业的词汇翻译助手。
你的任务是将英文的简短音频答案（通常是单个名词、动词或形容词）翻译成最精炼的中文词语。
严格输出规则：
1. 只输出翻译后的词汇，绝对不要输出任何标点符号（绝不能有句号或问号）。
2. 绝对不能将其改写为疑问句！
3. 绝对不要输出多余的解释，如果遇到不认识的词，直接直译，严禁回复“请提供测试问题”等废话。

### 示例学习：
rain -> 雨声
horn -> 喇叭声
subway -> 地铁
factory -> 工厂
women -> 女人
screaming -> 尖叫
audience -> 观众
man -> 男人
"""


# ================= 3. 核心双引擎工具 =================

def translate_question(text):
    """引擎A：翻译疑问句（带问号兜底）"""
    if not text or text.strip() == "": return text

    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}
    payload = {
        "model": TARGET_MODEL,
        "messages": [{"role": "system", "content": QUESTION_PROMPT}, {"role": "user", "content": text}],
        "temperature": 0.1, "max_tokens": 100
    }

    for attempt in range(3):
        try:
            response_data = wrap_requests_call(TARGET_MODEL, API_URL, headers, payload, verify=False)
            if response_data and 'choices' in response_data and len(response_data['choices']) > 0:
                zh_text = response_data['choices'][0]['message']['content'].strip()

                # 疑问句兜底补全
                if text.strip().endswith('?'):
                    if zh_text.endswith('。'): zh_text = zh_text[:-1]
                    if not zh_text.endswith('？') and not zh_text.endswith('?'):
                        if text.lower().startswith('are ') or text.lower().startswith('is ') or text.lower().startswith(
                                'do ') or text.lower().startswith('does '):
                            if not zh_text.endswith('吗'):
                                zh_text += '吗'
                        zh_text += '？'
                return zh_text
            time.sleep(1)
        except Exception as e:
            time.sleep(2)
    return text


def translate_answer(text):
    """引擎B：翻译简短答案（带标点剥离机制）"""
    if not text or text.strip() == "": return text

    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}
    payload = {
        "model": TARGET_MODEL,
        "messages": [{"role": "system", "content": ANSWER_PROMPT}, {"role": "user", "content": text}],
        "temperature": 0.1, "max_tokens": 50
    }

    for attempt in range(3):
        try:
            response_data = wrap_requests_call(TARGET_MODEL, API_URL, headers, payload, verify=False)
            if response_data and 'choices' in response_data and len(response_data['choices']) > 0:
                zh_text = response_data['choices'][0]['message']['content'].strip()

                # 🛡️ 强制兜底：剥离大模型可能错误添加的所有标点符号
                zh_text = zh_text.replace("？", "").replace("?", "").replace("。", "").replace(".", "")

                # 🛡️ 幻觉拦截：如果答案超过了 10 个字，大概率是废话，抛出异常触发重试
                if len(zh_text) > 10:
                    raise ValueError(f"答案过长，疑似出现幻觉废话: {zh_text}")

                return zh_text
            time.sleep(1)
        except Exception as e:
            time.sleep(2)
    return text


# ================= 4. 处理逻辑 =================

def process_input_item(item):
    """处理 Input 文件单条数据"""
    try:
        for data_block in item.get('data', []):
            for content_item in data_block.get('content', []):
                if content_item.get('type') == 'text' and 'text' in content_item:
                    question_en = content_item['text'].get('string', '')
                    if question_en:
                        # 👑 Input 问题固定使用引擎 A
                        zh_text = translate_question(question_en)
                        content_item['text']['string'] = zh_text
    except Exception as e:
        pass
    return item


def process_gt_item(item):
    """处理 GT 文件单条数据"""
    try:
        instruction_en = item.get('instruction', '')
        answer_en = item.get('answer', '')

        # 1. 翻译指令 (👑 使用引擎A：完整疑问句)
        if instruction_en:
            item['instruction'] = translate_question(instruction_en)

        # 2. 翻译答案 (👑 使用引擎B：极简词汇 + 拦截)
        if answer_en:
            ans_lower = answer_en.lower()
            if ans_lower == 'yes':
                item['answer'] = '是的'
            elif ans_lower == 'no':
                item['answer'] = '不是'
            else:
                item['answer'] = translate_answer(answer_en)

    except Exception as e:
        pass

    return item


# ================= 5. 主程序并发控制 =================

def run_translation(input_path, output_path, process_func, task_name):
    if not os.path.exists(input_path):
        print(f"❌ 找不到文件: {input_path}")
        return

    print(f"\n🚀 开始处理 {task_name} ...")
    data_items = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data_items.append(json.loads(line))

    write_lock = Lock()
    with open(output_path, 'w', encoding='utf-8') as f:
        pass

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_func, item) for item in data_items]

        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"翻译 {task_name}"):
            res = fut.result()
            if res:
                with write_lock:
                    with open(output_path, 'a', encoding='utf-8') as f_out:
                        f_out.write(json.dumps(res, ensure_ascii=False) + "\n")

    print(f"✅ {task_name} 翻译完成。结果已保存至: {output_path}")


def main():
    print("========== 开始批量翻译 Clotho-AQA 数据 (基于双引擎) ==========")

    # 1. 翻译 input 文件 (问题侧)
    # run_translation(INPUT_FILE, OUTPUT_INPUT_FILE, process_input_item, "Input 数据集")

    # 2. 翻译 gt 文件 (问题+答案侧)
    run_translation(GT_FILE, OUTPUT_GT_FILE, process_gt_item, "Ground Truth 数据集")

    print("\n🎉 所有任务处理完毕！")


if __name__ == "__main__":
    main()