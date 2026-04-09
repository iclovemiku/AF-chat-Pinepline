import json
import random
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm

# ================= 配置 =================
REPO_ROOT = Path(__file__).resolve().parents[3]
AFCHAT_DATA_DIR = REPO_ROOT / "data" / "afchat"
INPUT_FILE = str(AFCHAT_DATA_DIR / "datasets" / "af_chat_Gemini_Final_Narrative_16_cleaned.jsonl")
OUTPUT_CANDIDATES = str(AFCHAT_DATA_DIR / "test_sets" / "test_set_candidates_800_balanced.jsonl")
CANDIDATE_POOL_SIZE = 800

# 关键声学术语库 (用于打分)
TECH_TERMS = [
    "混响", "Reverb", "底噪", "Noise Floor", "削波", "Clipping",
    "频段", "Frequency", "近讲效应", "Proximity Effect",
    "瞬态", "Transient", "掩蔽", "Masking", "高通", "High-pass",
    "低通", "Low-pass", "动态范围", "Dynamic Range"
]


def calculate_quality_score(entry):
    """
    打分逻辑保持不变
    """
    score = 0
    chat = entry.get('chat_structure', {})

    # 1. 轮数得分
    num_turns = len(chat)
    if num_turns < 3: return -1
    score += num_turns * 2

    # 2. 文本内容合并
    full_text = ""
    audio_count = 0
    for turn in chat.values():
        if "Human" in turn:
            full_text += turn["Human"].get("Text", "")
            if "Audio" in turn["Human"]: audio_count += 1
        if "AI" in turn:
            full_text += turn["AI"].get("Text", "")

    # 3. 多音频得分
    if audio_count > 1:
        score += 5

        # 4. 术语密度得分
    for term in TECH_TERMS:
        if term in full_text:
            score += 1.5

    # 5. 长度惩罚
    if len(full_text) < 100: return -1
    if len(full_text) > 2000: score -= 2

    return score


def select_test_set_stratified():
    print("正在加载数据并进行二维分组...")

    # [关键修改] 使用嵌套字典: buckets[Scenario][Reasoning] = [(score, item), ...]
    data_buckets = defaultdict(lambda: defaultdict(list))
    total_valid = 0

    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        for line in tqdm(f):
            try:
                item = json.loads(line)
                score = calculate_quality_score(item)

                if score > 0:
                    scenario = item.get('scenario', 'Unknown')
                    # 获取推理类型，处理一下格式可能有的星号等
                    reasoning = item.get('reasoning_type', 'Unknown').replace("**", "").strip()

                    # 存入二维桶
                    data_buckets[scenario][reasoning].append((score, item))
                    total_valid += 1
            except:
                continue

    print(f"有效数据: {total_valid} 条。开始二维均衡采样...")

    final_candidates = []

    # 1. 第一层：计算每个 Scenario 应分配的名额
    scenarios = list(data_buckets.keys())
    if not scenarios:
        print("错误：没有找到有效数据")
        return

    quota_per_scenario = CANDIDATE_POOL_SIZE // len(scenarios)

    print(f"检测到 {len(scenarios)} 种剧本，每种剧本目标采样: {quota_per_scenario} 条")

    for scenario in scenarios:
        reasoning_types = list(data_buckets[scenario].keys())
        if not reasoning_types: continue

        # 2. 第二层：计算该剧本下，每个 Reasoning Type 应分配的名额
        # 例如：该剧本分50条，下面有5种推理类型，则每种取10条
        quota_per_reasoning = quota_per_scenario // len(reasoning_types)

        # 如果整除后有余数，随机分配给其中几个类型
        remainder = quota_per_scenario % len(reasoning_types)

        print(
            f"  -> 剧本 [{scenario[:20]}...] 包含 {len(reasoning_types)} 种推理类型，每类约采 {quota_per_reasoning} 条")

        for idx, r_type in enumerate(reasoning_types):
            items = data_buckets[scenario][r_type]

            # 计算当前类型的实际目标配额（处理余数）
            current_quota = quota_per_reasoning + (1 if idx < remainder else 0)

            # 排序：优先取高分
            items.sort(key=lambda x: x[0], reverse=True)

            # 采样策略：从前 30% 高分中随机抽取，兼顾质量和多样性
            # 如果样本不足，则全取
            top_n = int(len(items) * 0.3)
            pool_size = max(top_n, current_quota * 2)  # 确保池子够大
            candidate_pool = items[:pool_size]

            if len(candidate_pool) < current_quota:
                selected = candidate_pool  # 不够就全拿
            else:
                selected = random.sample(candidate_pool, current_quota)

            for score, item in selected:
                final_candidates.append(item)

    # 3. 最终检查与补齐
    # 因为取整问题，可能会少几条，或者因为某些类别数据不足
    print(f"初步采样完成，当前数量: {len(final_candidates)}")

    # 如果不足 300 条，从所有剩余的高分数据中随机补齐
    if len(final_candidates) < CANDIDATE_POOL_SIZE:
        needed = CANDIDATE_POOL_SIZE - len(final_candidates)
        print(f"数量不足，正在全局补齐 {needed} 条...")

        # 收集所有未选中的数据
        selected_ids = set(item['id'] for item in final_candidates)
        all_remainders = []
        for s_map in data_buckets.values():
            for r_list in s_map.values():
                for score, item in r_list:
                    if item['id'] not in selected_ids:
                        all_remainders.append((score, item))

        # 从剩余数据中按分数选
        all_remainders.sort(key=lambda x: x[0], reverse=True)
        if len(all_remainders) >= needed:
            # 在前 500 个高分备胎里随机选，增加随机性
            backup_pool = all_remainders[:max(needed * 5, 500)]
            patch_items = random.sample(backup_pool, needed)
            for _, item in patch_items:
                final_candidates.append(item)

    # 打乱顺序，避免同类扎堆
    random.shuffle(final_candidates)

    print(f"✅ 最终选出 {len(final_candidates)} 条二维均衡的高质量数据，写入 {OUTPUT_CANDIDATES}")

    with open(OUTPUT_CANDIDATES, 'w', encoding='utf-8') as f:
        for item in final_candidates:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    select_test_set_stratified()