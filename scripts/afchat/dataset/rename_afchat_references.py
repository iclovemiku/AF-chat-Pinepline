import json
import re
from pathlib import Path
from tqdm import tqdm

# ================= 配置路径 =================
REPO_ROOT = Path(__file__).resolve().parents[3]
AFCHAT_DATA_DIR = REPO_ROOT / "data" / "afchat"
INPUT_FILE = str(AFCHAT_DATA_DIR / "datasets" / "af_chat_Gemini_Final_Narrative_16_train.jsonl")  # 原始文件
OUTPUT_FILE = str(AFCHAT_DATA_DIR / "datasets" / "af_chat_Gemini_Final_Narrative_16_cleaned.jsonl")  # 修复后的文件

# 中文顺序词映射
CHINESE_NUMS = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十"]


def clean_dialogue_filenames(item):
    chat = item.get("chat_structure", {})

    # 1. 提取所有音频的出场顺序 (去除后缀，提取纯 ID)
    ordered_ids = []
    for turn_key, turn_val in chat.items():
        human = turn_val.get("Human", {})
        if "Audio" in human:
            audio_str = human["Audio"]
            # 切分并清理
            files = [f.strip() for f in audio_str.split(',')]
            for f in files:
                if not f: continue
                # 提取去除了 .wav 的 base_id
                base_id = f.replace(".wav", "").replace(".mp3", "")
                if base_id not in ordered_ids:
                    ordered_ids.append(base_id)

    total_audios = len(ordered_ids)
    if total_audios == 0:
        return item

    # 2. 构建终极正则替换规则
    replacements = []
    for idx, base_id in enumerate(ordered_ids):
        # 决定替换词
        if total_audios == 1:
            replacement_text = "这段音频"
        else:
            num_str = CHINESE_NUMS[idx + 1] if (idx + 1) < len(CHINESE_NUMS) else str(idx + 1)
            replacement_text = f"第{num_str}段音频"

        # 👑 【终极正则】：将中文前缀打碎为 4 个独立可选的部分
        # Part 1: 指代词或序号 (如：这、那、该、第一、这两...) + 可选空格
        part_pointer = r"(?:(?:这|那|该|第)?[一二两三四五六七八九十\d]*\s*)?"
        # Part 2: 量词 (如：个、段、首...) + 可选空格
        part_classifier = r"(?:(?:个|段|首)\s*)?"
        # Part 3: 名词 (如：音频、录音、声音...) + 可选空格
        part_noun = r"(?:(?:音频|录音|声音|片段|文件|视频|原声)\s*)?"
        # Part 4: 连接词或标点 (如：是、:、：...) + 可选空格
        part_link = r"(?:[:：是]\s*)?"

        # 组合前缀
        prefix_pattern = part_pointer + part_classifier + part_noun + part_link

        # 完整模式：前缀 + ID + 后缀(.wav) + 尾随空格
        # 注意末尾的 \s* 非常关键，它会把英文 ID 遗留的多余空格吃掉，让中文排版紧凑
        pattern = prefix_pattern + re.escape(base_id) + r"(?:\.(?:wav|mp3|flac|ogg|m4a))?\s*"

        # 编译正则（忽略大小写）
        replacements.append((re.compile(pattern, re.IGNORECASE), replacement_text))

    # 3. 遍历对话并执行替换
    for turn_key, turn_val in chat.items():
        # 替换 Human 文本
        if "Human" in turn_val and "Text" in turn_val["Human"]:
            text = turn_val["Human"]["Text"]
            for pat, rep in replacements:
                text = pat.sub(rep, text)
            turn_val["Human"]["Text"] = text

        # 替换 AI 文本
        if "AI" in turn_val and "Text" in turn_val["AI"]:
            text = turn_val["AI"]["Text"]
            for pat, rep in replacements:
                text = pat.sub(rep, text)
            turn_val["AI"]["Text"] = text

    return item


def main():
    print("🧹 开始执行终极版文件名幻觉清洗 (解决叠词与语法错乱)...")

    processed_count = 0
    with open(INPUT_FILE, 'r', encoding='utf-8') as f_in, \
            open(OUTPUT_FILE, 'w', encoding='utf-8') as f_out:

        lines = f_in.readlines()
        for line in tqdm(lines, desc="Cleaning Data"):
            try:
                item = json.loads(line)
                cleaned_item = clean_dialogue_filenames(item)
                f_out.write(json.dumps(cleaned_item, ensure_ascii=False) + "\n")
                processed_count += 1
            except Exception as e:
                print(f"Error parsing line: {e}")

    print(f"✅ 清洗完成！成功处理 {processed_count} 条数据。")


if __name__ == "__main__":
    main()