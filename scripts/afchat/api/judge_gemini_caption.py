import json
import os
import base64
import time
import urllib3
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from tqdm import tqdm

# ✅ 引入你本地的日志封装
from local_api_logger import wrap_requests_call

# ================= 0. 环境配置 =================
proxy = "http://x00957272:%40Xh200225@proxyau.huawei.com:8080/"
os.environ['HTTP_PROXY'] = proxy
os.environ['HTTPS_PROXY'] = proxy

urllib3.disable_warnings()

# ================= 1. 配置区域 =================
API_KEY = 'sk-RmO6UXQwfCYzh4nnAMnzshiS1QbJp2ctK0hUwOquBlnZXc0r'
API_URL = 'https://az.gptplus5.com/v1/chat/completions'
JUDGE_MODEL = "gemini-3.1-pro-preview"
MAX_WORKERS = 4
OUTPUT_SCORES = "/mnt/data1/xyj/dirization/audiocaption/audiocaps_test_zh/ stage4_aqa_baseline_drop_ultrachat_backbone_stage3_yingjie /llm_judge_results.jsonl"

# 文件路径配置
INFER_FILE = "/mnt/data1/xyj/dirization/audiocaption/audiocaps_test_zh/ stage4_aqa_baseline_drop_ultrachat_backbone_stage3_yingjie /infer_result.json"
CAPTION_FILE = "/mnt/data1/xyj/dirization/audiocaption/audiocaps_test_zh/audiocaps_caption.json"
AUDIO_BASE_DIR = "/mnt/data1/xyj/dirization/audiocaption/audiocaps_test/audio_wav_10s"



# ================= 2. 核心工具函数 =================
def encode_audio_base64(path):
    """读取本地音频并转为 Base64 编码"""
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode('utf-8')
    except Exception as e:
        print(f"⚠️ 读取音频失败 {path}: {e}")
        return None


def load_eval_data():
    """加载预测文本、标准答案，并拼接音频路径"""
    print("📂 正在加载并匹配本地数据...")
    with open(CAPTION_FILE, 'r', encoding='utf-8') as f:
        ground_truths = json.load(f)

    eval_data = []
    missing_refs = 0

    with open(INFER_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            data = json.loads(line)
            audio_id = data.get('id')
            prediction = data.get('response', '')
            reference = ground_truths.get(audio_id)

            if reference:
                eval_data.append({
                    "id": audio_id,
                    "wav_file": os.path.join(AUDIO_BASE_DIR, audio_id),
                    "prediction": prediction,
                    "reference": reference
                })
            else:
                missing_refs += 1

    print(f"✅ 成功加载匹配了 {len(eval_data)} 条评测数据！")
    if missing_refs > 0:
        print(f"⚠️ 警告: 有 {missing_refs} 个预测结果未找到对应的标准答案，已跳过。")
    return eval_data


# ================= 3. 裁判提示词 =================
JUDGE_SYSTEM_PROMPT = """
You are an expert Audio-Linguistic Analyst. Your task is to evaluate the quality of a long-form audio caption (Target Caption) based on its alignment with a provided "Ground Truth Summary", the ACTUAL INPUT AUDIO, and its internal linguistic quality.
Note: The captions are in Chinese, but you must evaluate them based on the semantic meaning.

### EVALUATION RUBRIC:
1. Temporal Consistency (1-5): Does the caption describe events in a logical, chronological order?
2. Information Density vs. Hallucination (1-5): Does the caption provide specific details without "making up" sounds not present in the AUDIO/reference?
3. Acoustic Fidelity (1-5): How well does the caption describe the texture of the sound (volume, pitch, distance, environment)?
4. Semantic Alignment (Pass/Fail): Does the caption match the core events identified in the ground truth and audio?

### OUTPUT FORMAT:
You MUST output a valid JSON object with the following exact keys:
{
      "temporal_consistency": <int between 1 and 5>,
  "information_density": <int between 1 and 5>,
  "acoustic_fidelity": <int between 1 and 5>,
  "semantic_alignment": "<'Pass' or 'Fail'>",
  "reasoning": "<Short explanation for your scores in Chinese>"
}
"""


# ================= 4. 核心执行函数 (多模态 + 日志封装) =================
def evaluate_single_item(item):
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}

    # 1. 将音频转为 Base64
    b64_audio = encode_audio_base64(item['wav_file'])

    # 2. 构建文本 Prompt
    user_prompt = f"""
    [Ground Truth Summary]: {item['reference']}
    [Target Caption to Evaluate]: {item['prediction']}

    Please listen to the provided audio carefully and evaluate the Target Caption.
    """

    # 3. 组装多模态内容列表
    content_list = []
    if b64_audio:
        content_list.append({
            "type": "input_audio",
            "input_audio": {"data": b64_audio, "format": "wav"}
        })
    else:
        user_prompt += "\n[WARNING: Audio file missing, please evaluate based on Reference only.]"

    content_list.append({
        "type": "text",
        "text": user_prompt
    })

    payload = {
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": content_list}
        ],
        "temperature": 0.1
    }

    # 4. 请求 API (使用你的日志封装函数)
    for attempt in range(3):
        try:
            # ✅ 这里换成了 wrap_requests_call
            response_data = wrap_requests_call(JUDGE_MODEL, API_URL, headers, payload, verify=False)

            if response_data and 'choices' in response_data and len(response_data['choices']) > 0:
                content_str = response_data['choices'][0]['message']['content']

                # 清洗 JSON
                if "```json" in content_str:
                    content_str = content_str.split("```json")[1].split("```")[0].strip()
                elif "```" in content_str:
                    content_str = content_str.split("```")[1].split("```")[0].strip()

                scores = json.loads(content_str)
                item['judge_scores'] = scores
                return item
            else:
                time.sleep(2)
        except Exception as e:
            # print(f"API请求或解析报错: {e}")
            time.sleep(2)

    return None


# ================= 5. 主程序 =================
def main():
    print(f"👨‍⚖️ 开始多模态 LLM-as-a-Judge 评测 (裁判: {JUDGE_MODEL})...")
    eval_data = load_eval_data()
    if not eval_data: return

    # 先测试第 1 条数据，确保连通性和日志记录正常
    print("\n🧪 正在试跑第 1 条数据...")
    test_result = evaluate_single_item(eval_data[0])
    if not test_result:
        print("❌ 试跑失败！请检查 API 连通性、Base64 音频格式或 JSON 解析逻辑。")
        return
    else:
        print(f"✅ 试跑成功！返回打分: {json.dumps(test_result['judge_scores'], ensure_ascii=False)}")
        print("\n🚀 开始全量并发评测...")

    # 清空输出文件
    with open(OUTPUT_SCORES, 'w', encoding='utf-8') as f:
        pass

    results = []
    write_lock = Lock()

    # 将第一条成功的数据写入
    with write_lock:
        with open(OUTPUT_SCORES, 'a', encoding='utf-8') as f_out:
            f_out.write(json.dumps(test_result, ensure_ascii=False) + "\n")
    results.append(test_result)

    # 提交剩余的并发任务，并加入进度条
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(evaluate_single_item, item): item for item in eval_data[1:]}

        for fut in tqdm(as_completed(futures), total=len(eval_data) - 1, desc="评测进度"):
            res = fut.result()
            if res:
                results.append(res)
                with write_lock:
                    with open(OUTPUT_SCORES, 'a', encoding='utf-8') as f_out:
                        f_out.write(json.dumps(res, ensure_ascii=False) + "\n")

    print(f"\n🎉 评测全部完成！共成功完成 {len(results)} 条，原始数据已保存至: {OUTPUT_SCORES}")

    # ===== 打印平均分报告 =====
    if len(results) > 0:
        t_c, i_d, a_f = 0, 0, 0
        pass_count = 0
        for r in results:
            scores = r.get('judge_scores', {})
            t_c += scores.get('temporal_consistency', 0)
            i_d += scores.get('information_density', 0)
            a_f += scores.get('acoustic_fidelity', 0)
            if scores.get('semantic_alignment', '').lower() == 'pass':
                pass_count += 1

        count = len(results)
        print("\n📊 === 最终平均分报告 ===")
        print(f"时序一致性 (Temporal Consistency) : {t_c / count:.2f} / 5.0")
        print(f"信息密度与幻觉 (Info Density)     : {i_d / count:.2f} / 5.0")
        print(f"声学保真度 (Acoustic Fidelity)  : {a_f / count:.2f} / 5.0")
        print(f"语义对齐通过率 (Pass Rate)      : {(pass_count / count) * 100:.1f}%")


if __name__ == "__main__":
    main()