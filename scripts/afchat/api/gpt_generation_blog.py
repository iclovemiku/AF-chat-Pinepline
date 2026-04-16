import json
import time
import os
import math
import random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm  # pip install tqdm

# 假设 local_api_logger 就在同一目录下，或者在 PYTHONPATH 中
try:
    from local_api_logger import wrap_requests_call, print_recent_calls
except ImportError:
    # mock 以防用户没有该文件
    def wrap_requests_call(*args, **kwargs):
        raise ImportError("请确保 local_api_logger 包对当前脚本可见，或删除相关日志代码")


    def print_recent_calls(*args, **kwargs):
        pass

# ================= 配置区域 =================

API_KEY = 'sk-12xfP2hJSqWQgA8JkxHTFT8VwqAWtCYKjsfAdpkEKepfEZHP'
API_URL = 'https://az.gptplus5.com/v1/chat/completions'
MODEL = "gemini-3-pro-preview"

REPO_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_FILE = str(REPO_ROOT / "data" / "blog_generation" / "chinese_podcast_dataset_casual.jsonl")
MAX_WORKERS = 10  # 并发线程数

# --- 控制参数 ---
TARGET_TOTAL_COUNT =  10# 生成总数
NUM_CATEGORIES_TO_GENERATE = 2  # 自动生成的领域数量

# ================= Prompt 模板 =================

SYSTEM_PROMPT_CATEGORY = """
你是一个对当下流行趋势非常敏感的内容策划。
你的任务是构思多样化的中文播客（Podcast）内容领域或栏目分类。
请避开过于宽泛的词（如"生活"），使用更具吸引力的分类名称（如'奇闻怪谈', '科技创新趋势', '亲密关系密码'）。
输出必须严格遵守 JSON 格式：{"categories": ["分类1", "分类2", ...]}
"""

SYSTEM_PROMPT_TOPIC = """
你是一个中文播客网络的创意总监。
你的任务是根据给定的领域，生成具体的、有吸引力的、适合双人对话的中文话题。
输出必须严格遵守 JSON 格式：{"topics": ["话题1", "话题2", ...]}
"""

# --- [修改] 更加强调随性和去广播化的 System Prompt ---
SYSTEM_PROMPT_SCRIPT = """
你是一位擅长撰写自然对话的编剧。
你的目标是生成极其自然、口语化的中文对话脚本，模拟两个朋友私下聊天的录音片段。

**核心原则（必须严格遵守）：**
1.  **语言**：使用**简体中文**。除非是极其通用的术语，否则请尽量使用中文表达。
2.  **口语化 (Orality)**：
    - 杜绝书面语！
    - 大量使用中文口语填充词（“那个...”、“就是...”、“呃...”、“其实吧”、“对对对”）。
    - 允许句子中途被打断或重组。
3.  **交互流 (Flow)**：
    - 避免机械的一问一答。
    - 增加自然的插话（Speaker B 在 Speaker A 说话时表示赞同或惊讶）。
    - 增加语气助词（“嘛”、“呢”、“呗”、“啊”）。
4.  **去广播化 (Anti-Broadcasting)**：
    - **严禁**使用任何正式开场（如“大家好，欢迎收听”、“我是主持人...”）。
    - **严禁**使用任何正式结尾（如“感谢收听”、“下期再见”）。
    - 对话必须像是**中途切入 (In Media Res)** 的片段，就像你走进房间刚好听到他们在聊最起劲的地方。

**输出格式：**
必须输出一个 JSON 对象，包含 "dialogue" 键，对应一个列表。
列表中的每个元素包含：
- "speaker": "A" 或 "B" (用于区分角色)
- "emotion": (可选) 如 "疑惑", "兴奋", "大笑", "沉思", "调侃"
- "text": 语音文本内容。
"""


# ================= 核心工具函数 =================

def collect_stream_data(stream_generator, verbose=False):
    """从 SSE 流中收集完整文本"""
    content_parts = []
    for line in stream_generator:
        line = line.strip()
        if not line or not line.startswith('data: '):
            continue
        data = line[6:].strip()
        if data == '[DONE]':
            continue
        try:
            parsed = json.loads(data)
            if not parsed.get('choices'): continue
            delta = parsed['choices'][0].get('delta', {})
            if content := delta.get('content'):
                content_parts.append(content)
        except (json.JSONDecodeError, KeyError):
            continue
    return ''.join(content_parts)


def call_llm_api(messages, temperature=0.7, json_mode=True):
    """API 调用封装"""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": True,
        "temperature": temperature
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    try:
        response_stream = wrap_requests_call(
            model=MODEL,
            url=API_URL,
            headers=headers,
            payload=payload,
            user="dataset_generator",
            verify=False
        )
        return collect_stream_data(response_stream)
    except Exception as e:
        print(f"API Request Error: {e}")
        return None


# ================= 业务逻辑函数 =================

def generate_auto_categories(count=5):
    """步骤 0: 让 AI 自动决定领域"""
    user_prompt = f"""
    请构思 {count} 个互不相同的、适合制作成 1-2 分钟短节目的播客领域。
    要求覆盖不同风格（例如：一个科技类、一个情感类、一个悬疑类等），确保多样性。
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_CATEGORY},
        {"role": "user", "content": user_prompt}
    ]

    print(f"正在让 AI 头脑风暴 {count} 个领域...")
    raw_content = call_llm_api(messages, temperature=0.8)

    if raw_content:
        try:
            data = json.loads(raw_content)
            cats = data.get("categories", [])
            return cats[:count]
        except json.JSONDecodeError:
            print("解析领域 JSON 失败")
    return []


def generate_topics(category, count=5):
    """步骤 1: 根据领域生成具体话题"""
    user_prompt = f"""
    请生成 {count} 个属于 "{category}" 领域下的具体话题。
    要求：
    1. 话题具体，适合在 2 分钟内聊出一个小高潮。
    2. 不要重复。
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_TOPIC},
        {"role": "user", "content": user_prompt}
    ]
    raw_content = call_llm_api(messages, temperature=0.8)
    if raw_content:
        try:
            data = json.loads(raw_content)
            return data.get("topics", [])[:count]
        except json.JSONDecodeError:
            pass
    return []


def generate_script(topic_info):
    """步骤 2: 生成脚本"""
    topic = topic_info['topic']
    category = topic_info['category']
    style = topic_info['style']

    style_prompt_map = {
        "casual": "风格：完全放松的闲聊，像两个老朋友在喝酒撸串时的对话，大量笑声。",
        "debate": "风格：观点激烈的交锋，直接反驳对方，节奏很快。",
        "deep_dive": "风格：对一个八卦或现象的深入剖析，充满好奇心。"
    }

    # --- [修改] 这里的 Prompt 增加了强制性的结构约束，禁止正式开场 ---
    user_prompt = f"""
    **背景**：这是两个朋友关于 "{category}" 的私下聊天录音。
    **话题**："{topic}"
    **要求**：{style_prompt_map.get(style, "casual")}

    **特别生成约束（必须严格遵守）**：
    1. **禁止广播腔**：
       - **绝对不要**说：“大家好，欢迎来到...”、“今天我们聊聊...”、“我是主持人...”。
       - **绝对不要**说：“感谢收听”、“总结一下...”、“下期再见”。
       - 如果出现这些词，脚本即为废品。

    2. **直接切入 (Start In Media Res)**：
       - 想象你们已经聊了十分钟，麦克风突然录进来了。
       - **第一句话**必须直接是一个具体的细节、一句感叹、或者一个突兀的问题。
       - 好的开场示例：“诶，你昨天看那个新闻了吗，简直离谱...”、“我跟你说，我刚想明白一件事...”、“不是，我就不理解为什么...”。

    3. **随意的结尾**：
       - 结尾不要升华主题，不要总结。
       - 可以在一个笑话中结束，或者被别的事情打断（“诶外卖好像到了”），或者只是话题自然淡出。

    4. **口语化细节**：
       - 包含口吃、重复（“我...我觉得...就是那个...”）。
       - 包含语气词（“哈？”、“啧”、“哎哟”）。

    5. **轮次与字数**：
       - 请生成 **4到5轮** 对话（共 8-10 条 JSON）。
       - 必须遵循 [Speaker A] -> [Speaker B] -> [Speaker A]... 的交替顺序。
       - 每段话内容充实（30-60字），拒绝简短的“是的”、“对”。

    请生成 JSON 脚本。
    """

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_SCRIPT},
        {"role": "user", "content": user_prompt}
    ]

    # [修改] 稍微提高 temperature 到 0.85，让开场更随机
    raw_content = call_llm_api(messages, temperature=0.85)

    if raw_content:
        try:
            content = json.loads(raw_content)
            dialogue = content.get("dialogue", [])

            # --- 后处理：强制偶数检查 ---
            # 如果 AI 生成了奇数个（例如9个），移除最后一条，使其变为8个（4轮）
            if len(dialogue) > 0 and len(dialogue) % 2 != 0:
                # print(f"Warning: AI 生成了 {len(dialogue)} 条对话（奇数），自动移除最后一条以保持偶数。")
                dialogue.pop()

            # --- 后处理：强制 Speaker 名称交替 ---
            # 即使 AI 内容很随意，我们依然打上 "主持人" 和 "嘉宾" 的标签以便后续数据处理
            # 这里的 "主持人" 仅代表发起话题的一方，不代表职业身份
            if len(dialogue) >= 2:
                sp1_name = "主持人"
                sp2_name = "嘉宾"
                for i, item in enumerate(dialogue):
                    if i % 2 == 0:
                        item["speaker"] = sp1_name
                    else:
                        item["speaker"] = sp2_name

            return {
                "category": category,
                "topic": topic,
                "style": style,
                "language": "zh",
                "conversation": dialogue
            }
        except json.JSONDecodeError:
            print(f"Error parsing script for: {topic}")
    return None


# ================= 主程序 =================

def main():
    print(f"=== 开始任务: 目标生成 {TARGET_TOTAL_COUNT} 条数据 ===")
    print("=== 规则: 4-5轮对话 (8-10句), 偶数话轮, 风格: 极度口语化/无开场白 ===")

    # --- 第一阶段：自动生成领域 ---
    categories = generate_auto_categories(count=NUM_CATEGORIES_TO_GENERATE)

    if not categories:
        print("错误：未能生成任何领域，程序终止。")
        return

    print(f"AI 设计的领域: {categories}")

    # --- 第二阶段：计算分配并生成话题 ---
    base_count = TARGET_TOTAL_COUNT // len(categories)
    remainder = TARGET_TOTAL_COUNT % len(categories)

    all_tasks = []

    print("\n=== 正在生成具体话题列表 ===")
    for i, cat in enumerate(categories):
        count_for_this_cat = base_count + (1 if i < remainder else 0)
        if count_for_this_cat <= 0:
            continue

        print(f"  > 领域 '{cat}': 需生成 {count_for_this_cat} 个话题...")
        topics = generate_topics(cat, count=count_for_this_cat)

        for t in topics:
            style = random.choice(["casual", "debate", "deep_dive"])
            all_tasks.append({"category": cat, "topic": t, "style": style})

    all_tasks = all_tasks[:TARGET_TOTAL_COUNT]
    print(f"\n准备就绪，共 {len(all_tasks)} 个脚本任务。")

    # --- 第三阶段：并发生成脚本 ---
    results = []
    print(f"\n=== 开始生成脚本 (并发数: {MAX_WORKERS}) ===")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {executor.submit(generate_script, task): task for task in all_tasks}

        for future in tqdm(as_completed(future_to_task), total=len(all_tasks), desc="Progress"):
            try:
                data = future.result()
                if data and data.get('conversation'):
                    # 只有当对话数量 > 0 才保存
                    if len(data['conversation']) > 0:
                        results.append(data)
            except Exception as exc:
                print(f"Task generated an exception: {exc}")

    # --- 第四阶段：保存 ---
    output_dir = os.path.dirname(OUTPUT_FILE)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"\n=== 保存结果至 {OUTPUT_FILE} ===")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for entry in results:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"成功保存 {len(results)} 条数据。")
    print("=" * 30)


if __name__ == "__main__":
    import urllib3

    urllib3.disable_warnings()
    main()