import json
import os
from pathlib import Path

# ================= 配置区 =================
REPO_ROOT = Path(__file__).resolve().parents[3]
AFCHAT_DATA_DIR = REPO_ROOT / "data" / "afchat"
TEST_SET_PATH = str(AFCHAT_DATA_DIR / "test_sets" / "af_chat_test_200_GOLD_FINAL.jsonl")  # 测试集文件路径
TRAIN_SET_PATH = str(AFCHAT_DATA_DIR / "datasets" / "af_chat_Gemini_Final_Narrative_16_cleaned.jsonl")  # 原始训练集文件路径
OUTPUT_PATH = str(AFCHAT_DATA_DIR / "datasets" / "af_chat_Gemini_Final_Narrative_16_filtered_train.jsonl")  # 过滤后的训练集路径


# ==========================================

def filter_training_data():
    test_audio_files = set()

    # 1. 提取测试集中的所有音频文件名 (建立黑名单)
    print("正在扫描测试集音频文件...")
    if not os.path.exists(TEST_SET_PATH):
        print(f"错误: 测试集文件 {TEST_SET_PATH} 不存在！")
        return

    with open(TEST_SET_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                data = json.loads(line)
                # 检查顶层 ID (通常是主音频)
                top_id = data.get("id", "")
                if ".wav" in top_id:
                    for sub_id in top_id.split(','):
                        test_audio_files.add(sub_id.strip())

                # 遍历对话结构提取所有引用的 Audio
                chat_struct = data.get("chat_structure", {})
                for turn in chat_struct.values():
                    for role in ["Human", "AI"]:
                        audio_field = turn.get(role, {}).get("Audio", "")
                        if audio_field:
                            # 处理逗号分隔的多文件情况
                            files = [f.strip() for f in audio_field.split(',')]
                            test_audio_files.update(files)
            except json.JSONDecodeError:
                continue

    print(f"测试集共引用了 {len(test_audio_files)} 个唯一音频文件。")

    # 2. 过滤训练集
    print(f"开始过滤训练集...")
    total_train_lines = 0
    removed_lines = 0

    with open(TRAIN_SET_PATH, 'r', encoding='utf-8') as f_in, \
            open(OUTPUT_PATH, 'w', encoding='utf-8') as f_out:

        for line in f_in:
            line = line.strip()
            if not line: continue

            total_train_lines += 1
            try:
                data = json.loads(line)
                current_line_audios = set()

                # 提取当前行引用的所有音频
                top_id = data.get("id", "")
                if ".wav" in top_id:
                    for sub_id in top_id.split(','):
                        current_line_audios.add(sub_id.strip())

                chat_struct = data.get("chat_structure", {})
                for turn in chat_struct.values():
                    for role in ["Human", "AI"]:
                        audio_field = turn.get(role, {}).get("Audio", "")
                        if audio_field:
                            files = [f.strip() for f in audio_field.split(',')]
                            current_line_audios.update(files)

                # 判断是否有交集
                if current_line_audios.intersection(test_audio_files):
                    removed_lines += 1
                else:
                    # 没有出现在测试集中，保留
                    f_out.write(json.dumps(data, ensure_ascii=False) + '\n')

            except json.JSONDecodeError:
                f_out.write(line + '\n')  # 保持原始错误行或根据需要处理

    print("-" * 30)
    print(f"过滤完成！")
    print(f"训练集总行数: {total_train_lines}")
    print(f"因音频冲突删除的行数: {removed_lines}")
    print(f"最终保留行数: {total_train_lines - removed_lines}")
    print(f"保存至: {OUTPUT_PATH}")


if __name__ == "__main__":
    filter_training_data()