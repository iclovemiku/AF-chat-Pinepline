import json
import re


def convert_dataset_with_gt(input_filepath, ref_filepath, output_filepath):
    # 1. 读取参考答案 JSON 文件并存入字典
    print(f"正在读取参考答案文件: {ref_filepath}...")
    with open(ref_filepath, 'r', encoding='utf-8') as f:
        reference_data = json.load(f)

    processed_count = 0

    # 2. 同时打开原始数据输入文件和最终的输出文件
    print(f"正在处理主数据并写入: {output_filepath}...")
    with open(input_filepath, 'r', encoding='utf-8') as infile, \
            open(output_filepath, 'w', encoding='utf-8') as outfile:

        for line in infile:
            if not line.strip():
                continue

            original_item = json.loads(line.strip())

            # 提取相对路径 (id)
            relative_path = original_item.get("id", "")

            # 提取用户问题
            prompt_raw = original_item.get("prompt", "")
            match = re.search(r'\[unused30\](.*?)\[unused10\]\[unused9\]助手：', prompt_raw)
            user_text = match.group(1) if match else "未提取到文本"

            # 提取助手的回答
            assistant_text = original_item.get("response", "")

            # ================= 新增：构建 gt (参考答案) 字典 =================
            gt_dict = {}
            ref_answer = reference_data.get(relative_path)

            if ref_answer:
                # 兼容处理：如果字典里是列表，则遍历生成 caption_1, caption_2...
                if isinstance(ref_answer, list):
                    for i, caption in enumerate(ref_answer, 1):
                        gt_dict[f"caption_{i}"] = caption
                # 兼容处理：如果字典里是普通字符串，直接生成 caption_1
                elif isinstance(ref_answer, str):
                    gt_dict["caption_1"] = ref_answer
            # ===============================================================

            # 3. 构建新的数据结构
            new_item = {
                "dataset": "AudioCaps",
                "meta_prompt": [
                    "你是一个智能助手，你生成综合质量（有用性，事实性，无害性）极好的回复。",
                    ""
                ],
                "data": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "audio",
                                "audio": {
                                    "type": "relative_path",
                                    "format": "audio/wav",
                                    "relative_path": relative_path,
                                    "tar_path": "audios/000000.tar",  # 按照要求统一为该路径
                                    "duration": 10,
                                    "units": "",
                                    "transcript": "",
                                    "gt": gt_dict  # 将构建好的 gt 字典放入
                                }
                            },
                            {
                                "type": "text",
                                "text": {
                                    "type": "string",
                                    "format": "utf-8",
                                    "string": user_text
                                }
                            }
                        ]
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "text",
                                "text": {
                                    "type": "string",
                                    "format": "utf-8",
                                    "string": assistant_text
                                }
                            }
                        ]
                    }
                ]
            }

            # 4. 逐行写入 JSONL
            json_str = json.dumps(new_item, ensure_ascii=False)
            outfile.write(json_str + '\n')

            processed_count += 1

    print(f"转换完成！共处理了 {processed_count} 条数据。")

# 运行脚本（请确保将下面的文件名替换为你实际的文件名）
input_file = '/mnt/data1/xyj/dirization/audiocaption/audiocaps_test_zh/infer_result.json'  # 原有的对话数据文件
reference_file = '/mnt/data1/xyj/dirization/audiocaption/audiocaps_test_zh/audiocaps_caption_zh.json'  # 包含参考答案的那个JSON文件
output_file = '/mnt/data1/xyj/dirization/audiocaption/audiocaps_test_zh/converted_data.jsonl'  # 最终生成的 JSONL 文件

convert_dataset_with_gt(input_file, reference_file, output_file)
