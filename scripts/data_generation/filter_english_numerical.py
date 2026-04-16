import os
import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEGMENT_DIR = REPO_ROOT / "data" / "dialogue_generation" / "segment_text_round"


def contains_english_or_digits(text):
    """检查文本是否包含英文字母或数字（排除[SPEAKER0]/[SPEAKER1]和Speaker 0:/1:等标签）"""
    # 移除特定标签，如 [SPEAKER0]、[SPEAKER1]
    filtered_text = re.sub(r'\[SPEAKER[12]\]', '', text)

    # 移除类似 "Speaker 0:"、"Speaker1:" 等前缀（忽略大小写）
    filtered_text = re.sub(r'(?i)speaker\s*[12]\s*:', '', filtered_text)

    # 检查是否包含英文字母
    if re.search(r'[a-zA-Z]', filtered_text):
        return True

    # 检查是否包含数字（包括整数和小数）
    if re.search(r'\d', filtered_text):
        return True

    return False


def process_files(root_dir):
    """遍历目录并删除包含英文或数字的TXT文件（排除特定标签）"""
    deleted_count = 0
    kept_count = 0

    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith('.txt'):
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()

                    if contains_english_or_digits(content):
                        os.remove(file_path)
                        print(f"已删除: {file_path}")
                        deleted_count += 1
                    else:
                        print(f"保留: {file_path}")
                        kept_count += 1
                except Exception as e:
                    print(f"处理文件 {file_path} 时出错: {str(e)}")

    print(f"\n完成! 共删除了 {deleted_count} 个文件，保留了 {kept_count} 个文件。")


if __name__ == "__main__":
    folder_path = DEFAULT_SEGMENT_DIR

    if folder_path.exists():
        process_files(str(folder_path))
    else:
        print(f"指定的路径不存在: {folder_path}")
