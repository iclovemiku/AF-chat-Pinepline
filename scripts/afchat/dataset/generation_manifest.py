import json
import re
from pathlib import Path


def convert_audio_dataset(input_path, output_path):
    # 用来按数字大小正确排序 Turn 1, Turn 2, Turn 10 ...
    def get_turn_num(turn_key):
        match = re.search(r'\d+', turn_key)
        return int(match.group()) if match else 0

    with open(input_path, 'r', encoding='utf-8') as infile, \
            open(output_path, 'w', encoding='utf-8') as outfile:

        for line in infile:
            line = line.strip()
            if not line:
                continue

            # 读取原始数据
            original_data = json.loads(line)
            chat_structure = original_data.get("chat_structure", {})

            # 初始化目标格式
            target_data = {
                "dataset": "MRMAudio",
                "meta_prompt": [
                    "你生成综合质量很好的回复。",
                    "你是一位专业的音频声学分析专家。你的目标是**直接、专业、客观**地回答用户关于音频的问题。### 严格输出规则：1. **语言**：必须全程使用**中文**回答。2. **零废话**：不要说“你好”、“我明白了”或“让我们来分析”等客套话。直接开始分析。3. **无列表**：禁止使用 Markdown 列表（如 1. 2. 3. 或 - ），请使用自然段落。4. **长度控制**：回答尽量精炼（150字以内），直击要害。5. **专业术语**：在解释原因时，请使用物理声学术语（如：混响 Reverb、瞬态 Transient、近讲效应 Proximity Effect、底噪 Noise Floor、频段掩蔽 Frequency Masking 等），并保留英文术语括号。"
                ],
                "data": []
            }

            # 确保对话按照 Turn 顺序处理
            sorted_turns = sorted(chat_structure.keys(), key=get_turn_num)

            for turn in sorted_turns:
                turn_content = chat_structure[turn]

                # -------------------------
                # 1. 处理 Human (user) 侧
                # -------------------------
                if "Human" in turn_content:
                    human_msg = turn_content["Human"]
                    user_content_list = []

                    # 检查并处理音频 (可能有多个)
                    if "Audio" in human_msg and (human_msg["Audio"] != None and human_msg["Audio"] != ""):
                        # 按照逗号分割多个音频文件，并去除首尾空格
                        audio_files = [f.strip() for f in human_msg["Audio"].split(',')]

                        for audio_file in audio_files:
                            if not audio_file: continue
                            user_content_list.append({
                                "type": "audio",
                                "audio": {
                                    "type": "relative_path",
                                    "format": "audio/wav",
                                    "relative_path": audio_file,
                                    "tar_path": "audios/000000.tar",  # 统一填充
                                    # 下列参数在原数据中缺失，暂用示例的固定值作为占位符
                                    "duration": 10,
                                    "units": "",
                                    "transcript": "",
                                    "num_audio_samples": 83200
                                }
                            })

                    # 检查并处理文本
                    if "Text" in human_msg:
                        user_content_list.append({
                            "type": "text",
                            "text": {
                                "type": "string",
                                "format": "utf-8",
                                "string": human_msg["Text"]
                            }
                        })

                    # 拼装 user 数据
                    target_data["data"].append({
                        "role": "user",
                        "content": user_content_list
                    })

                # -------------------------
                # 2. 处理 AI (assistant) 侧
                # -------------------------
                if "AI" in turn_content:
                    ai_msg = turn_content["AI"]
                    assistant_content_list = []

                    if "Text" in ai_msg:
                        assistant_content_list.append({
                            "type": "text",
                            "text": {
                                "type": "string",
                                "format": "utf-8",
                                "string": ai_msg["Text"]
                            }
                        })

                    # 拼装 assistant 数据
                    target_data["data"].append({
                        "role": "assistant",
                        "content": assistant_content_list
                    })

            # 将转换后的数据写回 JSONL
            outfile.write(json.dumps(target_data, ensure_ascii=False) + '\n')

    print(f"转换完成！已保存至: {output_path}")


REPO_ROOT = Path(__file__).resolve().parents[3]
AFCHAT_DATA_DIR = REPO_ROOT / "data" / "afchat"
MISC_DATA_DIR = REPO_ROOT / "data" / "misc"


# 使用示例
if __name__ == "__main__":
    INPUT_FILE = str(AFCHAT_DATA_DIR / "datasets" / "af_chat_Gemini_Final_Narrative_19_ContentBalanced.jsonl")
    OUTPUT_FILE = str(MISC_DATA_DIR / "MRMAudio_000003.jsonl")

    convert_audio_dataset(INPUT_FILE, OUTPUT_FILE)