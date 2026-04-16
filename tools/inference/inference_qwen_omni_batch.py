import json
import os
from pathlib import Path
import soundfile as sf
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info

# ================= 配置区域 =================

REPO_ROOT = Path(__file__).resolve().parents[2]
AFCHAT_DATA_DIR = REPO_ROOT / "data" / "afchat"
AFCHAT_TEST_SET_DIR = AFCHAT_DATA_DIR / "test_sets"
AFCHAT_EVAL_DIR = AFCHAT_DATA_DIR / "eval_outputs"

# 测试集路径
INPUT_TEST_SET = str(AFCHAT_TEST_SET_DIR / "af_chat_test_200_GOLD_FINAL.jsonl")
# 音频目录
AUDIO_DIR = "/mnt/data1/xyj/dirization/聚类数据/audio_16k_mono"
# 输出路径
OUTPUT_PREDICTIONS = str(AFCHAT_EVAL_DIR / "eval_predictions_qwen_omni.jsonl")

# 模型路径
MODEL_PATH = "/mnt/data1/xyj/dirization/models/models--Qwen--Qwen2.5-Omni-3B/snapshots/f75b40e3da2003cdd6e1829b1f420ca70797c34e"

# 推理配置
USE_AUDIO_IN_VIDEO = True
MAX_WORKERS = 1  # 本地模型推理，减少并发避免显存不足

# System Prompt
SYSTEM_PROMPT = """你是一位专业的音频声学分析专家。
你的目标是**直接、专业、客观**地回答用户关于音频的问题。

### 严格输出规则：
1. **语言**：必须全程使用**中文**回答。
2. **零废话**：不要说"你好"、"我明白了"或"让我们来分析"等客套话。直接开始分析。
3. **无列表**：禁止使用 Markdown 列表（如 1. 2. 3. 或 - ），请使用自然段落。
4. **长度控制**：回答尽量精炼（150字以内），直击要害。
5. **专业术语**：在解释原因时，请使用物理声学术语（如：混响 Reverb、瞬态 Transient、近讲效应 Proximity Effect、底噪 Noise Floor、频段掩蔽 Frequency Masking 等），并保留英文术语括号。
"""

# ================= 加载模型 =================

print("Loading model and processor...")
model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    device_map="auto"
)

processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH)

print("Model loaded successfully.\n")


# ================= 核心推理函数 =================

def infer_single_item(item):
    """
    对单个 item 进行逐轮推理 (Turn-by-Turn Inference)
    """
    chat_structure = item.get('chat_structure', {})
    if not chat_structure:
        return None

    # 初始化对话上下文，只包含 System Prompt
    conversation_history = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
    ]

    predicted_chat = {}

    # 按照轮次顺序排序: "Turn 1", "Turn 2", ...
    turn_keys = sorted(chat_structure.keys(), key=lambda x: int(x.split()[1]))

    for turn_key in turn_keys:
        turn_data = chat_structure[turn_key]
        human_data = turn_data.get("Human", {})

        human_text = human_data.get("Text", "")
        audio_str = human_data.get("Audio", "")

        # 1. 构建当前轮次的 User 消息
        user_content = []
        if audio_str:
            files = [f.strip() for f in audio_str.split(',')]
            for f in files:
                if not f:
                    continue
                audio_path = os.path.join(AUDIO_DIR, f)
                if os.path.exists(audio_path):
                    user_content.append({"type": "audio", "audio": audio_path})
                else:
                    print(f"Warning: Audio not found: {audio_path}")

        user_content.append({"type": "text", "text": human_text})

        # 将当前 User 消息追加到历史中
        conversation_history.append({"role": "user", "content": user_content})

        # 2. 调用模型进行当前轮次的推理
        try:
            text = processor.apply_chat_template(
                conversation_history,
                add_generation_prompt=True,
                tokenize=False
            )
            audios, images, videos = process_mm_info(conversation_history, use_audio_in_video=USE_AUDIO_IN_VIDEO)
            inputs = processor(
                text=text,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=USE_AUDIO_IN_VIDEO
            )
            inputs = inputs.to(model.device).to(model.dtype)

            # 【修复核心 1】获取输入序列（Prompt）的 Token 长度
            input_length = inputs["input_ids"].shape[1]

            # 推理生成+
            text_ids, _ = model.generate(**inputs, use_audio_in_video=USE_AUDIO_IN_VIDEO)

            # 【修复核心 2】通过切片，只保留模型全新生成的 Token，剔除输入的 Prompt
            generated_ids = text_ids[:, input_length:]

            # 直接解码新生成的 Token 即可，不需要再做字符串 split 处理
            generated_text = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0].strip()

        except Exception as e:
            print(f"Error processing item {item.get('id', 'unknown')} at {turn_key}: {e}")
            generated_text = "[ERROR]"

        # 3. 记录当前轮次的预测结果
        predicted_chat[turn_key] = {
            "Human": human_data,
            "Target_Model_AI": {"Text": generated_text},
            "Ground_Truth_AI": turn_data.get("AI", {})
        }

        # 4. 将模型生成的回答作为 Assistant 角色追加到历史中，供下一轮使用
        conversation_history.append({
            "role": "assistant",
            "content": [{"type": "text", "text": generated_text}]
        })

    # 将完整的多轮预测结果写回 item
    item['predicted_chat'] = predicted_chat
    return item


# ================= 主程序 =================

def main():
    print(f"🚀 开始使用 Qwen2.5-Omni 进行批量多轮推理...")

    # 加载测试集
    candidates = []
    if os.path.exists(INPUT_TEST_SET):
        with open(INPUT_TEST_SET, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    candidates.append(json.loads(line))
                except:
                    pass
    else:
        print(f"❌ 找不到测试集文件: {INPUT_TEST_SET}")
        print("请确保测试集文件存在于当前目录")
        return

    print(f"✅ 加载了 {len(candidates)} 条测试数据\n")

    # 试跑第一条
    print(f"🧪 试跑第 1 条数据...")
    test_item = candidates[0]
    result = infer_single_item(test_item)

    if not result:
        print("\n❌ 试跑失败！")
        return
    else:
        print(f"✅ 试跑成功！")
        # 打印第一轮和最后一轮的结果供确认
        turn_keys = sorted(result['predicted_chat'].keys(), key=lambda x: int(x.split()[1]))
        if turn_keys:
            first_turn = turn_keys[0]
            last_turn = turn_keys[-1]
            print(f"🤖 {first_turn} 模型回答:\n{result['predicted_chat'][first_turn]['Target_Model_AI']['Text']}\n")
            if first_turn != last_turn:
                print(f"🤖 {last_turn} 模型回答:\n{result['predicted_chat'][last_turn]['Target_Model_AI']['Text']}\n")

        print("开始全量跑测...\n")

    # 创建输出目录
    os.makedirs(os.path.dirname(OUTPUT_PREDICTIONS) if os.path.dirname(OUTPUT_PREDICTIONS) else ".", exist_ok=True)

    # 写入第一条试跑成功的数据
    with open(OUTPUT_PREDICTIONS, 'w', encoding='utf-8') as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")

    # 批量推理剩余数据
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(infer_single_item, item): item['id'] for item in candidates[1:]}

        for fut in tqdm(as_completed(futures), total=len(candidates) - 1):
            res = fut.result()
            if res:
                with open(OUTPUT_PREDICTIONS, 'a', encoding='utf-8') as f_out:
                    f_out.write(json.dumps(res, ensure_ascii=False) + "\n")

    print(f"\n✅ 完成。结果已保存至: {OUTPUT_PREDICTIONS}")


if __name__ == "__main__":
    main()