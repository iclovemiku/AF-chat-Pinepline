import json
import os
from pathlib import Path
from tqdm import tqdm

# ================= 1. 配置路径 =================
REPO_ROOT = Path(__file__).resolve().parents[3]
AFCHAT_DATA_DIR = REPO_ROOT / "data" / "afchat"
TEST_FILE = str(AFCHAT_DATA_DIR / "test_sets" / "af_chat_test_200_GOLD_FINAL.jsonl")  # 你刚选出来的 200 条测试集
TRAIN_RAW_FILE = str(AFCHAT_DATA_DIR / "datasets" / "af_chat_cleaned_filenames_v3.jsonl")  # 你的 8.5 万条原始训练集
TRAIN_CLEAN_FILE = str(AFCHAT_DATA_DIR / "datasets" / "af_chat_train_85k_cleaned.jsonl")  # 清洗后的纯净训练集


def extract_audio_ids_from_item(item):
    """从一条数据中提取所有涉及的音频基础 ID (不带后缀)"""
    audio_ids = set()

    # 1. 提取元数据中的 ID (如果有的话)
    if 'id' in item:
        base_id = item['id'].replace('.wav', '').replace('.mp3', '').strip()
        audio_ids.add(base_id)

    # 2. 深入 chat_structure 提取所有多模态对话中用到的音频
    chat = item.get("chat_structure", {})
    for turn_val in chat.values():
        human = turn_val.get("Human", {})
        if "Audio" in human:
            audio_str = human["Audio"]
            # 处理 "ID1.wav, ID2.wav" 这种格式
            files = [f.strip() for f in audio_str.split(',')]
            for f in files:
                if f:
                    base_id = f.replace('.wav', '').replace('.mp3', '').strip()
                    audio_ids.add(base_id)

    return audio_ids


def main():
    print("🛡️ 开始执行数据集防污染清洗 (Decontamination)...")

    # --- 第一步：收集测试集中所有的“受保护音频 ID” ---
    test_audio_set = set()
    if not os.path.exists(TEST_FILE):
        print(f"❌ 找不到测试集文件: {TEST_FILE}")
        return

    with open(TEST_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line)
                ids = extract_audio_ids_from_item(item)
                test_audio_set.update(ids)
            except:
                pass

    print(f"📌 测试集 (200条) 中共提取出 {len(test_audio_set)} 个独立的音频文件。")
    print("这些音频将被列入训练集的【黑名单】。")

    # --- 第二步：清洗训练集 ---
    processed_count = 0
    removed_count = 0
    kept_count = 0

    with open(TRAIN_RAW_FILE, 'r', encoding='utf-8') as f_in, \
            open(TRAIN_CLEAN_FILE, 'w', encoding='utf-8') as f_out:

        # 统计总行数用于进度条
        lines = f_in.readlines()

        for line in tqdm(lines, desc="Filtering Training Data"):
            processed_count += 1
            try:
                item = json.loads(line)
                # 提取这条训练数据用到的所有音频
                train_ids = extract_audio_ids_from_item(item)

                # 核心逻辑：求交集。如果交集不为空，说明这条训练数据用到了测试集的音频！
                if test_audio_set.intersection(train_ids):
                    removed_count += 1
                    continue  # 抛弃这条数据

                # 如果安全，则写入纯净文件
                f_out.write(line)  # 直接写入原样字符串，保持格式
                kept_count += 1

            except Exception as e:
                print(f"解析错误，跳过该行: {e}")

    print("\n" + "=" * 30)
    print("📊 清洗结果报告")
    print("=" * 30)
    print(f"总计处理训练集数据: {processed_count} 条")
    print(f"⚠️ 发现并剔除污染数据: {removed_count} 条")
    print(f"✅ 最终保留纯净数据: {kept_count} 条")
    print(f"📁 纯净训练集已保存至: {TRAIN_CLEAN_FILE}")


if __name__ == "__main__":
    main()