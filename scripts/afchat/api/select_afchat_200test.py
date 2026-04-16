import json
import random
from collections import defaultdict
from pathlib import Path
import numpy as np
import os
# ================= 配置 =================
REPO_ROOT = Path(__file__).resolve().parents[3]
AFCHAT_TEST_SET_DIR = REPO_ROOT / "data" / "afchat" / "test_sets"

# 输入：上一步生成的已验证文件
INPUT_VERIFIED_FILE = str(AFCHAT_TEST_SET_DIR / "af_chat_test_200_gemini_verified_strict.jsonl")

# 输出：最终提交的 Gold Test Set
OUTPUT_GOLD_FILE = str(AFCHAT_TEST_SET_DIR / "af_chat_test_200_GOLD_FINAL.jsonl")

# 目标数量
TARGET_SIZE = 200


def calculate_weighted_score(item):
    """
    计算加权得分。
    权重策略：Factuality (40%), Depth (40%), Usefulness (20%)
    """
    ver = item.get('verification', {})

    f = ver.get('factuality_score', 0)
    u = ver.get('usefulness_score', 0)
    d = ver.get('depth_score', 0)

    # --- 1. 一票否决线 ---
    # 如果事实性 < 4 (有幻觉)，直接淘汰，哪怕深度再高也不能要
    if f < 4: return -1
    if u < 3: return -1  # 格式太差也不要

    # --- 2. 加权公式 ---
    # 满分 5.0
    weighted_score = (f * 0.4) + (d * 0.4) + (u * 0.2)

    return weighted_score


def select_final_balanced_dataset():
    print("⚖️  开始执行最终均衡筛选 (Balanced Selection)...")

    # 1. 加载并清洗数据
    valid_pool = []
    if not os.path.exists(INPUT_VERIFIED_FILE):
        print("❌ 输入文件不存在，请先运行验证脚本！")
        return

    with open(INPUT_VERIFIED_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line)
                score = calculate_weighted_score(item)

                if score > 0:  # 说明通过了一票否决
                    item['final_weighted_score'] = score
                    valid_pool.append(item)
            except:
                pass

    print(f"🔹 验证通过池 (Factuality>=4): {len(valid_pool)} 条")

    if len(valid_pool) < TARGET_SIZE:
        print(f"⚠️ 警告：合格数据不足 {TARGET_SIZE} 条！将使用所有合格数据。")
        final_set = valid_pool
    else:
        # 2. 二维分桶 (Scenario x Reasoning)
        buckets = defaultdict(lambda: defaultdict(list))

        for item in valid_pool:
            scen = item.get('scenario', 'Unknown')
            # 清洗一下推理类型的格式，去除 ** 等符号
            reas = item.get('reasoning_type', 'Unknown').replace("**", "").split(":")[0].strip()

            buckets[scen][reas].append(item)

        # 3. 计算配额
        scenarios = list(buckets.keys())
        quota_per_scenario = TARGET_SIZE // len(scenarios)

        print(f"📊 分桶统计: 共有 {len(scenarios)} 种剧本，每种目标配额: {quota_per_scenario} 条")

        final_set = []

        # 4. 执行分层采样
        for scen in scenarios:
            reasonings = list(buckets[scen].keys())
            if not reasonings: continue

            # 每个剧本内部，再平分给不同的推理类型
            quota_per_reasoning = quota_per_scenario // len(reasonings)
            remainder = quota_per_scenario % len(reasonings)

            # print(f"  -> 剧本 [{scen[:15]}...] 含 {len(reasonings)} 种推理类型")

            for idx, r_type in enumerate(reasonings):
                candidates = buckets[scen][r_type]

                # 按加权分从高到低排序，优先选高质量的
                candidates.sort(key=lambda x: x['final_weighted_score'], reverse=True)

                # 计算当前子类的配额 (处理余数)
                current_quota = quota_per_reasoning + (1 if idx < remainder else 0)

                # 选取 Top N
                selected = candidates[:current_quota]
                final_set.extend(selected)

        # 5. 补齐逻辑 (如果分层采样后不足 200 条)
        if len(final_set) < TARGET_SIZE:
            needed = TARGET_SIZE - len(final_set)
            print(f"⚠️ 还需要补齐 {needed} 条数据，将从剩余的高分数据中选取...")

            # 找出所有没被选中的合格数据
            selected_ids = set(x['id'] for x in final_set)
            leftovers = [x for x in valid_pool if x['id'] not in selected_ids]

            # 按分数排序，取最好的补齐
            leftovers.sort(key=lambda x: x['final_weighted_score'], reverse=True)
            final_set.extend(leftovers[:needed])

    # 6. 保存最终结果
    random.shuffle(final_set)

    with open(OUTPUT_GOLD_FILE, 'w', encoding='utf-8') as f:
        for item in final_set:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # 7. 生成简报
    print("\n" + "=" * 30)
    print("🏆 最终测试集多样性报告")
    print("=" * 30)

    report_scen = defaultdict(int)
    scores = []

    for item in final_set:
        report_scen[item.get('scenario', 'Unknown')] += 1
        scores.append(item['final_weighted_score'])

    print(f"总数量: {len(final_set)}")
    print(f"平均质量分: {np.mean(scores):.2f} / 5.0")
    print("\n[剧本分布]")
    for k, v in report_scen.items():
        print(f"  - {k}: {v}")

    print("=" * 30)
    print(f"✅ 文件已保存: {OUTPUT_GOLD_FILE}")


if __name__ == "__main__":
    select_final_balanced_dataset()