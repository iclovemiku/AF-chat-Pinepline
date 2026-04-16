import os
import json
import shutil
from pathlib import Path


# --- 路径配置 ---
REPO_ROOT = Path(__file__).resolve().parents[3]
AFCHAT_DATA_DIR = REPO_ROOT / "data" / "afchat"
jsonl_file_path = str(AFCHAT_DATA_DIR / "test_sets" / "af_chat_test_200_GOLD_FINAL.jsonl")  # 修改为实际文件名
source_audio_dir = '/mnt/data1/xyj/dirization/聚类数据/audio_16k_mono'  # 音频源目录
target_output_dir = str(AFCHAT_DATA_DIR / "selected_test_audios")  # 目标保存目录

# 创建目标文件夹
os.makedirs(target_output_dir, exist_ok=True)


def find_audio_paths(obj):
    """递归查找所有 relative_path"""
    paths = []
    if isinstance(obj, dict):
        if obj.get('type') == 'audio' and 'audio' in obj:
            rel_path = obj['audio'].get('relative_path')
            if rel_path:
                paths.append(rel_path)
        for value in obj.values():
            paths.extend(find_audio_paths(value))
    elif isinstance(obj, list):
        for item in obj:
            paths.extend(find_audio_paths(item))
    return paths


def main():
    total_found = 0
    total_copied = 0

    print(f"开始处理 JSONL 文件: {jsonl_file_path}")

    with open(jsonl_file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                # 逐行解析 JSONL
                data_item = json.loads(line)
                # 提取这一行中所有的音频路径
                audio_files = find_audio_paths(data_item)

                for audio_file in audio_files:
                    total_found += 1
                    # 处理路径（防止 relative_path 带子文件夹）
                    source_path = os.path.join(source_audio_dir, audio_file)
                    target_path = os.path.join(target_output_dir, os.path.basename(audio_file))

                    if os.path.exists(source_path):
                        shutil.copy2(source_path, target_path)
                        total_copied += 1
                    else:
                        print(f"[警告] 第 {line_num} 行引用的文件不存在: {source_path}")

            except json.JSONDecodeError as e:
                print(f"[错误] 解析第 {line_num} 行失败: {e}")

    print("-" * 30)
    print(f"处理完成！")
    print(f"共发现引用音频: {total_found} 个")
    print(f"成功复制音频: {total_copied} 个")
    print(f"音频保存至: {target_output_dir}")


if __name__ == "__main__":
    main()