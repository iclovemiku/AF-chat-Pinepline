import json
import os
# 文件路径配置 (请确保文件在同级目录，或修改为绝对路径)
INFER_FILE = "/mnt/data1/xyj/dirization/audiocaption/AQA_zh/ stage4_aqa_baseline_drop_ultrachat_backbone_stage3_yingjie/infer_result.json"
GT_FILE = "/mnt/data1/xyj/dirization/audiocaption/AQA_zh/clotho_aqa_gt_zh_fixed.jsonl"
EVAL_OUTPUT_FILE = "/mnt/data1/xyj/dirization/audiocaption/AQA_zh/ stage4_aqa_baseline_drop_ultrachat_backbone_stage3_yingjie/llm_judge_result.jsonl"



# ================= 1. 配置文件路径 =================
# INFER_FILE = "infer_result.json"
# GT_FILE = "clotho_aqa_gt_zh_fixed.jsonl"
# EVAL_OUTPUT_FILE = "rule_based_eval_result.jsonl"


# ================= 2. 定制化规则匹配逻辑 =================
def evaluate_prediction(gt_answer, prediction):
    """
    根据给定的真实推断样本，进行定制化的规则匹配。
    返回 1 表示正确，0 表示错误。
    """
    if not prediction:
        return 0

    gt = str(gt_answer).strip().lower()
    # 统一将全角逗号、句号替换为半角，方便处理
    pred = str(prediction).strip().lower().replace("，", ",").replace("。", ".").replace("！", "!")

    # ---------------- 分支 1：处理参考答案为 "是的" ----------------
    if gt == "是的":
        # 常见正确预测模式：
        # "是", "是的", "是的, 鸟儿在鸣叫", "yes", "有", "对"

        # 排除包含强烈否定词的情况（防止“不，不是的”被误判）
        if any(neg in pred for neg in ["不是", "没有", "不,", "no"]):
            return 0

        # 如果包含肯定特征词
        if (pred.startswith("是") or
                pred.startswith("对") or
                pred.startswith("yes") or
                "是的" in pred or
                pred == "是" or
                ("有" in pred and "没有" not in pred)):
            return 1
        return 0

    # ---------------- 分支 2：处理参考答案为 "不是" ----------------
    elif gt == "不是":
        # 常见正确预测模式：
        # "不", "no", "不, 没有。", "不, 孩子们没有在奔跑。"

        if (pred.startswith("不") or
                pred.startswith("没") or
                pred.startswith("no") or
                "没有" in pred or
                "不是" in pred or
                pred == "不"):
            return 1
        return 0

    # ---------------- 分支 3：处理实体词 (如 "交通", "地铁", "观众") ----------------
    else:
        # 对于实体词，大模型如果回答正确，预测的句子里通常一定会包含这个核心词汇。
        # 例如：GT="地铁"，Pred="这是一列地铁的声音" -> 正确
        if gt in pred:
            return 1
        return 0


# ================= 3. 数据加载与对齐 =================
def load_data():
    """加载预测数据和GT数据并进行通过ID对齐"""
    gt_dict = {}
    if not os.path.exists(GT_FILE):
        print(f"❌ 找不到参考答案文件: {GT_FILE}")
        return []

    with open(GT_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                gt_dict[item['id']] = item

    infer_data = []
    if not os.path.exists(INFER_FILE):
        print(f"❌ 找不到预测结果文件: {INFER_FILE}")
        return []

    with open(INFER_FILE, 'r', encoding='utf-8') as f:
        try:
            content = f.read()
            infer_list = json.loads(content)
            for item in infer_list:
                infer_data.append(item)
        except json.JSONDecodeError:
            f.seek(0)
            for line in f:
                if line.strip():
                    infer_data.append(json.loads(line))

    # 对齐数据
    paired_data = []
    for infer_item in infer_data:
        uid = infer_item.get('id')
        if uid in gt_dict:
            # 兼容大模型结果常见的几种字段名，根据你的文件自动抓取
            prediction = infer_item.get('text') or infer_item.get('response') or infer_item.get(
                'predict') or infer_item.get('answer', '')

            # 过滤掉 input 里面原封不动的 prompt，只保留生成的预测部分
            # 有时 LLM 推理结果会包含 prompt，需要提取最后一个 [unused10] 后的内容（如果存在）
            if "[unused10]" in prediction:
                prediction = prediction.split("[unused10]")[-1]

            paired_data.append({
                "id": uid,
                "question": gt_dict[uid].get('instruction', ''),
                "gt_answer": gt_dict[uid].get('answer', ''),
                "prediction": prediction.strip()
            })
    return paired_data


# ================= 4. 主执行流 =================
def main():
    print("========== 开始基于规则的自动匹配评测 ==========")

    paired_data = load_data()
    print(f"✅ 成功对齐了 {len(paired_data)} 条测试数据。")

    if not paired_data:
        return

    correct_count = 0
    total_count = len(paired_data)

    # 打开文件写入结果
    with open(EVAL_OUTPUT_FILE, 'w', encoding='utf-8') as f_out:
        for item in paired_data:
            score = evaluate_prediction(item['gt_answer'], item['prediction'])
            correct_count += score

            result_item = {
                "id": item["id"],
                "question": item["question"],
                "gt_answer": item["gt_answer"],
                "prediction": item["prediction"],
                "rule_match_score": score
            }
            f_out.write(json.dumps(result_item, ensure_ascii=False) + "\n")

    accuracy = (correct_count / total_count) * 100 if total_count > 0 else 0

    print("\n🎉 评测完成！")
    print("=" * 40)
    print(f"📊 评测总数: {total_count}")
    print(f"✅ 正确数量: {correct_count}")
    print(f"🎯 准确率 (Accuracy): {accuracy:.2f}%")
    print("=" * 40)
    print(f"💾 详细评测结果已保存至: {EVAL_OUTPUT_FILE}")


if __name__ == "__main__":
    main()