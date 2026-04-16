import json
import os
from pathlib import Path

# ================= 配置路径 =================
REPO_ROOT = Path(__file__).resolve().parents[3]
AFCHAT_EVAL_DIR = REPO_ROOT / "data" / "afchat" / "eval_outputs"

# 1. 最初包含标准答案(Ground Truth)的参考文件
REFERENCE_FILE = str(AFCHAT_EVAL_DIR / "eval_predictions_gemini_2.5_flash.jsonl")

# 2. 你本地 Pangu 模型跑出来的预测文件
MY_MODEL_OUTPUT = "/mnt/data1/xyj/dirization/聚类数据/api_logger/aftest_inference/inference_history.jsonl"

# 3. 转换后输出的文件（将这个文件喂给你的打分脚本）
FORMATTED_OUTPUT = str(AFCHAT_EVAL_DIR / "stage4_aqa_baseline_drop_ultrachat_add_MRMAudio2.jsonl")


# ============================================

def load_reference_data(filepath):
    """
    加载参考文件，以第一轮的用户文本作为 Key，方便后续与本地模型结果对齐匹配。
    """
    ref_dict = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line.strip())
            # 提取 Turn 1 的用户文本作为唯一标识
            turn1_text = item['chat_structure']['Turn 1']['Human']['Text']
            ref_dict[turn1_text] = item
    return ref_dict


def main():
    print("⏳ 正在加载参考数据集 (提取 Ground Truth)...")
    ref_dict = load_reference_data(REFERENCE_FILE)

    formatted_results = []
    match_count = 0
    missing_count = 0

    print("⏳ 开始转换本地模型输出...")
    with open(MY_MODEL_OUTPUT, 'r', encoding='utf-8') as f:
        for line in f:
            my_item = json.loads(line.strip())
            data = my_item.get('data', [])

            if not data:
                continue

            # 提取本地模型第一轮的用户问题，用于去 ref_dict 里找标准答案
            first_turn_user_content = data[0].get('content', [])
            first_turn_text = ""
            for c in first_turn_user_content:
                if c.get('type') == 'text':
                    first_turn_text = c['text']['string']
                    break

            # 匹配原数据集
            if first_turn_text not in ref_dict:
                print(f"⚠️ 警告: 找不到对应的测试集数据，跳过该条。\n用户输入: {first_turn_text[:30]}...")
                missing_count += 1
                continue

            ref_item = ref_dict[first_turn_text]
            match_count += 1

            # 构建符合裁判脚本的格式
            new_item = {
                "id": ref_item["id"],
                "scenario": ref_item.get("scenario", ""),
                "predicted_chat": {}
            }

            # 遍历你本地模型的多轮对话 (两两一对：user 和 assistant)
            turn_idx = 1
            for i in range(0, len(data), 2):
                if i + 1 >= len(data):
                    break  # 避免最后一轮只有 user 没有 assistant

                user_turn = data[i]
                assistant_turn = data[i + 1]

                # 1. 解析 User 的音频文件名和文本
                audio_filenames = []
                user_text = ""
                for content in user_turn.get('content', []):
                    if content.get('type') == 'audio':
                        # 提取出 UZ7ZTZU2kSo.wav 这样的纯文件名
                        raw_path = content['audio']['relative_path']
                        audio_filenames.append(os.path.basename(raw_path))
                    elif content.get('type') == 'text':
                        user_text = content['text']['string']

                audio_str = ", ".join(audio_filenames)

                # 2. 解析 Assistant 的文本 (你的模型输出)
                assistant_text = ""
                for content in assistant_turn.get('content', []):
                    if content.get('type') == 'text':
                        assistant_text = content['text']['string']

                # 3. 提取 Ground Truth (从参考数据集中拿)
                turn_key = f"Turn {turn_idx}"
                ground_truth_text = "[No Reference]"
                if turn_key in ref_item['chat_structure']:
                    ground_truth_text = ref_item['chat_structure'][turn_key]['AI']['Text']

                # 4. 组装 Turn 数据
                new_item["predicted_chat"][turn_key] = {
                    "Human": {
                        "Audio": audio_str,
                        "Text": user_text
                    },
                    "Target_Model_AI": {
                        "Text": assistant_text
                    },
                    "Ground_Truth_AI": {
                        "Text": ground_truth_text
                    }
                }
                turn_idx += 1

            formatted_results.append(new_item)

    # 写入新文件
    os.makedirs(os.path.dirname(FORMATTED_OUTPUT), exist_ok=True)
    with open(FORMATTED_OUTPUT, 'w', encoding='utf-8') as f:
        for item in formatted_results:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"\n✅ 转换完成！")
    print(f"   - 成功匹配并转换: {match_count} 条")
    print(f"   - 匹配失败跳过: {missing_count} 条")
    print(f"   - 输出文件路径: {FORMATTED_OUTPUT}")


if __name__ == "__main__":
    main()