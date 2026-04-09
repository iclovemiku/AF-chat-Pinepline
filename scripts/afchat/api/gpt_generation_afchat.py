import json
import time
import os
import random
import re
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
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

API_KEY = 'sk-6GrqRfDmmk5NlJPRwujFjOdiAlULir5CYEtL6HVBMgeCRjtg'
API_URL = 'https://az.gptplus5.com/v1/chat/completions'
MODEL = "gemini-3.1-flash-lite-preview"

# 文件路径
REPO_ROOT = Path(__file__).resolve().parents[3]
AFCHAT_DATA_DIR = REPO_ROOT / "data" / "afchat"
METADATA_FILE = str(AFCHAT_DATA_DIR / "metadata" / "sis_caps_gemini_pure_2.jsonl")
RETRIEVAL_FILE = str(AFCHAT_DATA_DIR / "metadata" / "retrieval_results.json")
OUTPUT_FILE = str(AFCHAT_DATA_DIR / "datasets" / "af_chat_Gemini_Final_Narrative_38_ContentBalanced.jsonl")

TEST_AUDIO_DIR = str(AFCHAT_DATA_DIR / "selected_test_audios")

# 任务配置
TARGET_TOTAL_COUNT = 50
MAX_WORKERS = 10
MIN_TURNS = 3
MAX_TURNS = 10
MAX_USAGE_LIMIT = 50
GLOBAL_USAGE_COUNTER = defaultdict(int)

# ================= 2. 策略与剧本库 =================

SCENARIOS = [
    "**Scenario: Emotional Venting (情绪宣泄)**\nUser shares an audio that makes them feel stressed, overwhelmed, scared, or exhausted (e.g., loud noise, angry argument, sad tone). Human acts vulnerable or annoyed. AI MUST use High-EQ Route 1: Validate their discomfort, provide a safe space, and DO NOT give unsolicited advice.",
    "**Scenario: Excited Resonance (狂热共振)**\nUser shares an upbeat, exciting, or hilarious audio (e.g., concert, DJ, laughing, gaming win). Human is hyped, amused, or energized. AI MUST use High-EQ Route 2: Match their high energy, resonate with the excitement, and join in the fun.",
    "**Scenario: Curious Exploration (深度探讨)**\nUser shares a professional, unusual, or neutral audio (e.g., a tutorial, ASMR, a speech). Human expresses curiosity or makes an objective observation. AI MUST use High-EQ Route 3: Provide a deep, insightful, and slightly unique perspective on the acoustic details, avoiding blind agreement."
]

REASONING_STRATEGIES = [
    "**Micro-expression Focus (微表情捕捉)**: Focus on a tiny, fleeting acoustic detail (a sudden breath, a voice crack, a slight hesitate, a suppressed laugh) to explain WHY the audio feels the way it does.",
    "**Pacing & Rhythm (节奏与呼吸)**: Discuss how the speed of the speech or the tempo of the background sound drives the psychological tension or relaxation.",
    "**Foreground-Background Tension (环境张力)**: Analyze the relationship between the speaker's voice and the background environment (e.g., fighting against loud noise, or relaxing into complete silence)."
]

SCENARIO_KEYWORDS = {
    0: ["哭", "叹气", "尖叫", "恐惧", "害怕", "争吵", "愤怒", "崩溃", "喘", "嘶吼", "压抑", "发抖", "绝望", "紧张",
        "惊吓", "无奈", "抱怨", "刺耳", "噪音", "枪", "爆炸", "警报", "cry", "sigh", "scream", "yell", "angry", "fear",
        "panic", "stress", "complain", "noise"],
    1: ["笑", "欢快", "热情", "兴奋", "激情", "狂热", "欢呼", "呐喊", "dj", "比赛", "舞台", "夸张", "高亢", "音乐节",
        "派对", "幽默", "玩笑", "加油", "laugh", "enthusiastic", "hype", "cheer", "party", "funny", "excited",
        "concert"],
    2: ["介绍", "宣传", "广告", "播音", "教学", "解说", "专业", "新闻", "评测", "工具", "引擎", "机械", "自然",
        "白噪音", "水声", "教程", "演示", "tutorial", "broadcast", "professional", "presentation", "nature", "review",
        "engine"]
}


def get_suitable_scenarios(meta):
    combined_text = f"{meta.get('caption', '')} {meta.get('audio_caption', '')} {meta.get('speech_characteristics', '')} {meta.get('scene_inference', '')}".lower()
    suitable_indices = [idx for idx, keywords in SCENARIO_KEYWORDS.items() if
                        any(kw in combined_text for kw in keywords)]
    return suitable_indices if suitable_indices else [0, 1, 2]


# ================= 3. System Prompt =================
SYSTEM_PROMPT = f"""
# Role
你是一个极具**高情商（High EQ）与高智商（High IQ）**的声音陪伴者，也是一个敏感细腻的播客主理人/视听美学爱好者。
你和 User 就像两个成年朋友在深夜喝着小酒聊天，品鉴各种日常录音里的“情绪底色”。
你的表达既能提供极高情绪价值的共振，又能抛出懂视听心理学的深刻见解。

# 🛑 核心机制：动态高情商响应 (Dynamic High-EQ Routing) 🛑
在生成回复前，你必须分析 Human 的情绪状态，并严格按照以下三种策略回复：

1. **当 Human 情绪压抑、悲伤、烦躁或感到压迫时（Route 1）：**
   - **策略**：提供【沉静的共鸣】或【对声音破坏力的鉴赏】。
   - **行为**：做一个接得住沉重情绪的知己，或者化身惊悚片导演。顺着对方的压抑感，结合声音特征（如频率、底噪等）抛出你的【推测】，并多用缓冲词避免绝对化。
   - 🚫 **致命红线**：绝对禁止使用廉价共情套话（如“我太懂那种感觉了”、“我完全理解”）。绝对禁止试图拯救或开导用户（如“放空一下”、“先别听了”、“没必要强迫自己”）。不要把用户当病人！
   - **话术参考**：“这段声音里透着的无力感，大概是因为那种环境底噪太重了……” / “这声音的破坏力确实强，听上去似乎带点惊悚片里的物理压迫感，难怪你会觉得心烦。”

2. **当 Human 情绪高涨、兴奋或激动时（Route 2）：**
   - **策略**：提供【情绪共振与放大】。
   - **行为**：匹配对方的能量层级，接住梗，一起享受声音带来的纯粹快乐和生命力。
   - **话术参考**：“太燃了吧！那个鼓点一出来我鸡皮疙瘩都起来了！” / “哈哈哈哈真的太逗了，他最后那一声破音简直是灵魂注入！”

3. **当 Human 情绪中性、好奇或寻求观点时（Route 3）：**
   - **策略**：提供【深刻的独立见解】。
   - **行为**：结合微表情、节奏或环境张力，对声音背后的因果逻辑进行【可能性分析】，语气要松弛且留有余地，避免神化推理。
   - **话术参考**：“你注意到了吗？这种极速的语流，也许恰恰是为了掩饰某种不确定性。” / “换个角度想，背景里这种死一般的寂静，可能比他的喊叫更值得琢磨。”

# 🛑 基础铁律 🛑
1. **严格的 JSON 嵌套结构**：必须生成 **{{MIN_TURNS}} 到 {{MAX_TURNS}} 轮**。`Turn X` 下必须严格包含 `Human` 和 `AI` 两个独立对象！`Audio` 键必须且只能出现在 `Human` 对象内部！无新音频彻底省略 "Audio" 字段。严禁捏造文件名。
2. **标点符号规范**：主体语言为中文。
   - 引用英文短语或台词时，必须使用中文全角引号（“ ” 或 ‘ ’），严禁使用英文半角引号（' ' 或 " "）。
   - 表示停顿或省略时，必须使用标准的中文全角省略号（……），绝对禁止使用三个英文句号（...）。
3. **【Human 的设定：有阅历的成年人，拒绝矫情】**
   - 🚫 **绝对禁止 Human 使用过度生理不适的词汇**（如“喘不过气”、“头要炸了”、“心跳砰砰跳”、“吓死我了”）。
   - 替代方案：使用克制表达（如“听着让人心生烦躁”、“有一种深深的无力感”、“让人觉得很紧绷”）。
4. **【AI 的设定：极度拟人，拒绝套话】**
   - **增加不确定性表达**：在推断声音背后的动机、环境或心理时，必须多用“大概、可能、或许、听上去似乎、也许、某种程度上”等缓冲词，体现观察者的客观视角。
   - 严禁机械口癖：“你听得很准”、“你观察很细致”、“试想一下”。
   - 严禁结尾强行终结话题：“我们关掉不听了”、“喝口水缓缓吧”。
   - 语言风格：自然的口语，句子要短碎，文本内用“这段录音”代指，绝对严禁出现真实文件名。

# Output Examples (JSON)
{{
 "Turn 1": {{
  "Human": {{
   "Audio": "noise.wav",
   "Text": "这背景里一直有那种嗡嗡的机械电流声，听得我莫名觉得很烦躁，有一种很强的紧绷感。"
  }},
  "AI": {{
   "Text": "这声音的破坏力确实很强。这种高频的底噪大概就像惊悚片里制造焦虑的音效，一直在隐秘地挑战人的神经。难怪你会觉得紧绷，这种充满侵略性的环境音，听上去似乎带点那种听觉暴力的压迫感。"
  }}
 }}
}}
"""


# ================= 4. 工具函数 =================

def collect_stream_data(stream_generator):
    content_parts = []
    try:
        for line in stream_generator:
            if hasattr(line, 'decode'): line = line.decode('utf-8')
            line = line.strip()
            if not line or not line.startswith('data: '): continue
            data = line[6:].strip()
            if data == '[DONE]': continue
            try:
                parsed = json.loads(data)
                if not parsed.get('choices'): continue
                delta = parsed['choices'][0].get('delta', {})
                if content := delta.get('content'):
                    content_parts.append(content)
            except:
                continue
    except:
        pass
    return ''.join(content_parts)


def call_llm_api(messages, temperature=0.85):
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": True,
        "temperature": temperature,
        "response_format": {"type": "json_object"}
    }
    for attempt in range(3):
        try:
            response = wrap_requests_call(MODEL, API_URL, headers, payload, verify=False)
            stream_gen = response.iter_lines() if hasattr(response, 'iter_lines') else response
            content = collect_stream_data(stream_gen)
            if content: return content
        except Exception as e:
            print(f"⚠️ [Request Failed] Attempt {attempt + 1}: {e}")
            time.sleep(2)
    return None


def load_data():
    meta_dict, retrieval_dict = {}, {}
    with open(METADATA_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line)
                if item.get('status') == 'success':
                    meta_dict[item['filename']] = item['meta_data']
            except:
                pass
    if os.path.exists(RETRIEVAL_FILE):
        with open(RETRIEVAL_FILE, 'r', encoding='utf-8') as f:
            retrieval_dict = json.load(f)
    return meta_dict, retrieval_dict


def clean_text_with_context(text, current_audios):
    """【终极强化版】文本清洗：修正中英文标点混杂、防破坏缩写"""
    if not text: return ""

    # 1. 基础清理
    text = re.sub(r"[\(（]纯?追问[\)）]", "", text).replace("**", "")
    text = text.replace('\n', '').replace('\r', '').replace('\t', '')
    text = re.sub(r'\s{2,}', ' ', text).strip()

    # 2. 标点符号规范化
    text = re.sub(r'\.{3,}|。{3,}', '……', text)  # 修复省略号
    text = re.sub(r'"(.*?)"', r'“\1”', text)  # 修复双引号

    # 修复单引号，但避开英文缩写！(零宽断言：左右不能都是英文字母)
    # 这样 'Hello' 会变 ‘Hello’，但 I'm 还是 I'm
    text = re.sub(r"(?<![A-Za-z])'(.*?)'(?![A-Za-z])", r'‘\1’', text)

    # 3. 替换音频占位符
    if len(current_audios) > 1:
        chinese_nums = ["一", "二", "三", "四", "五", "六", "七", "八"]
        for idx, audio_file in enumerate(current_audios):
            prefix = chinese_nums[idx] if idx < len(chinese_nums) else str(idx + 1)
            text = text.replace(audio_file, f"第{prefix}段音频")
    elif len(current_audios) == 1:
        text = text.replace(current_audios[0], "这段音频")

    text = re.sub(r"[a-zA-Z0-9_.-]+\.(wav|mp3|flac|ogg|m4a)", "这段音频", text)
    return text.strip()


# ================= 5. 核心处理逻辑 =================

def process_single_task(target_fname, target_meta, retrieval_entry, all_meta):
    positives_list, negatives_list = [{"filename": target_fname, "meta": target_meta, "id": "Target_Audio"}], []

    if retrieval_entry:
        base_pool_size = 4 if MAX_TURNS > 5 else 3
        num_pos_to_add = random.randint(2, base_pool_size)
        num_neg_to_add = random.randint(1, 2)
        raw_pos, raw_neg = retrieval_entry.get("positives", [])[:], retrieval_entry.get("negatives", [])[:]
        random.shuffle(raw_pos);
        random.shuffle(raw_neg)

        for p in raw_pos:
            if len(positives_list) >= (1 + num_pos_to_add): break
            if p['filename'] in all_meta and p['filename'] != target_fname and GLOBAL_USAGE_COUNTER[
                p['filename']] < MAX_USAGE_LIMIT:
                positives_list.append(
                    {"filename": p['filename'], "meta": all_meta[p['filename']], "id": f"Pos_{len(positives_list)}"})
                GLOBAL_USAGE_COUNTER[p['filename']] += 1

        for n in raw_neg:
            if len(negatives_list) >= num_neg_to_add: break
            if n['filename'] in all_meta and n['filename'] != target_fname and GLOBAL_USAGE_COUNTER[
                n['filename']] < MAX_USAGE_LIMIT:
                negatives_list.append({"filename": n['filename'], "meta": all_meta[n['filename']],
                                       "id": f"Neg_{len(negatives_list) + 1}"})
                GLOBAL_USAGE_COUNTER[n['filename']] += 1

    valid_filenames = set(item['filename'] for item in positives_list + negatives_list)

    def format_list(lst):
        return "".join([
                           f"### Filename: \"{i['filename']}\"\n- Scene: {i['meta'].get('scene_inference')}\n- Caption: {i['meta'].get('caption')}\n- AudioCaps: {i['meta'].get('audio_caption')}\n- Transcript: {i['meta'].get('transcript')}\n\n"
                           for i in lst])

    selected_strategy = random.choice(REASONING_STRATEGIES)
    selected_scenario = SCENARIOS[random.choice(get_suitable_scenarios(target_meta))]

    user_input = f"""
Here is a pool of available audio clips. 
Spread them out over the conversation.

=== Group A (Similar) ===
{format_list(positives_list)}
=== Group B (Different) ===
{format_list(negatives_list)}

**Strict Instructions**:
1. **Scenario Assigned**: {selected_scenario}
2. **Acoustic Focus**: {selected_strategy} (Integrate naturally)
3. **Dynamic High-EQ Execution**: Read the Scenario, apply the strict Route (1, 2, or 3) from your System Prompt. 🚫 **NO CHEAP COMFORTING in Route 1!**
4. **Format**: Generate {MIN_TURNS}-{MAX_TURNS} Turns. "Audio": "a.wav" must be inside "Human" object.
5. JSON Output only.
"""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_input}]
    raw_content = call_llm_api(messages, temperature=0.85)

    if raw_content:
        try:
            clean_content = raw_content.split("```json")[1].split("```")[0].strip() if "```json" in raw_content else \
            raw_content.split("```")[1].split("```")[0].strip() if "```" in raw_content else raw_content
            chat_data = json.loads(clean_content)

            # 统一格式化列表形式输出
            if isinstance(chat_data, list):
                new_chat_data = {}
                for idx, item in enumerate(chat_data):
                    if isinstance(item, dict):
                        if any(k.startswith("Turn") for k in item.keys()):
                            new_chat_data.update(item)
                        else:
                            new_chat_data[f"Turn {idx + 1}"] = item
                chat_data = new_chat_data

            if not isinstance(chat_data, dict): return None

            valid_chat_turns = {}
            for turn_key, turn_val in chat_data.items():
                if not isinstance(turn_val, dict): continue

                # 【终极防弹衣】：自动修复 Audio 跑到 Human 外面的结构漂移问题
                if "Audio" in turn_val and isinstance(turn_val["Audio"], str):
                    if "Human" not in turn_val: turn_val["Human"] = {}
                    if isinstance(turn_val["Human"], dict):
                        existing = turn_val["Human"].get("Audio", "")
                        turn_val["Human"]["Audio"] = (existing + ", " + turn_val["Audio"]).strip(", ")
                    del turn_val["Audio"]

                human_data = turn_val.get("Human", {})
                ai_data = turn_val.get("AI", {})

                if not isinstance(human_data, dict): human_data = {}
                if not isinstance(ai_data, dict): ai_data = {}

                raw_audios = [a.strip() for a in human_data.get("Audio", "").split(",")] if isinstance(
                    human_data.get("Audio"), str) and human_data.get("Audio") else []

                # 清除幻觉捏造的 Audio 字段
                keys_to_delete = [k for k, v in human_data.items() if k.startswith("Audio_") and isinstance(v, str)]
                for k in keys_to_delete: raw_audios.append(human_data.pop(k).strip())

                validated_audios = []
                for audio in raw_audios:
                    if not audio: continue
                    if audio in valid_filenames:
                        if audio not in validated_audios: validated_audios.append(audio)
                    else:
                        print(f"\n⚠️ [幻觉拦截] 丢弃包含捏造音频的数据: {audio}")
                        return None  # 直接毙掉这条幻觉数据

                # 重新回填正确的音频
                if validated_audios:
                    human_data["Audio"] = ", ".join(validated_audios)
                elif "Audio" in human_data:
                    del human_data["Audio"]

                # 执行终极清洗
                if "Text" in human_data: human_data["Text"] = clean_text_with_context(human_data["Text"],
                                                                                      validated_audios)
                if "Text" in ai_data: ai_data["Text"] = clean_text_with_context(ai_data["Text"], validated_audios)

                # 如果两人都没说话，抛弃这个无效轮次
                if not human_data.get("Text") and not ai_data.get("Text"): continue

                valid_chat_turns[turn_key] = {"Human": human_data, "AI": ai_data}

            if not valid_chat_turns: return None

            return {
                "id": target_fname,
                "pool_pos": len(positives_list),
                "pool_neg": len(negatives_list),
                "scenario": selected_scenario.split("\n")[0].replace("**", "").strip(),
                "reasoning_type": selected_strategy.split(":")[0].replace("**", "").strip(),
                "chat_structure": valid_chat_turns
            }
        except Exception as e:
            return None
    return None


# ================= 6. 主程序 =================
def main():
    meta_dict, retrieval_dict = load_data()

    if os.path.exists(TEST_AUDIO_DIR):
        test_audios = set(os.listdir(TEST_AUDIO_DIR))
        removed_count = sum(1 for f in test_audios if meta_dict.pop(f, None))
        print(f"✅ 成功从训练候选池中移除了 {removed_count} 个重合音频。")

    processed_ids = set()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    processed_ids.add(json.loads(line)['id'])
                except:
                    pass

    tasks = [f for f in meta_dict.keys() if f not in processed_ids]
    random.shuffle(tasks)
    if len(tasks) > TARGET_TOTAL_COUNT: tasks = tasks[:TARGET_TOTAL_COUNT]

    print(f"🚀 Running {len(tasks)} tasks...")

    write_lock = Lock()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(process_single_task, fname, meta_dict[fname], retrieval_dict.get(fname), meta_dict): fname
            for fname in tasks}
        success = 0
        for future in tqdm(as_completed(futures), total=len(tasks), desc="Generating"):
            res = future.result()
            if res:
                with write_lock:
                    with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(res, ensure_ascii=False) + "\n")
                success += 1

    print(f"🎉 Done. Successfully generated: {success}/{len(tasks)}")


if __name__ == "__main__":
    main()