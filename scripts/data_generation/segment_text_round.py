import os
import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_FOLDER = REPO_ROOT / "data" / "dialogue_generation" / "output_dialogues"
DEFAULT_OUTPUT_BASE_DIR = REPO_ROOT / "data" / "dialogue_generation" / "segment_text_round"


def extract_dialogues(input_folder, output_base_dir):
    """
    从输入文件夹中的所有txt文件提取1-5轮对话，并保存到相应的输出文件夹

    Args:
        input_folder (str): 包含输入txt文件的文件夹路径
        output_base_dir (str): 输出文件夹的基础路径
    """
    # 创建输出文件夹
    output_dirs = {}
    # 修正：根据需求“1-5轮”，范围应为 range(2, 6)
    for n in range(1, 6):  # 2-5轮对话
        dir_path = os.path.join(output_base_dir, f"{n}_turn_dialogues")
        os.makedirs(dir_path, exist_ok=True)
        output_dirs[n] = dir_path

    # 处理每个txt文件
    for filename in os.listdir(input_folder):
        if not filename.endswith('.txt'):
            continue

        file_path = os.path.join(input_folder, filename)

        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # 修正：修改正则表达式
        # 1. 将 '\ ' (空格) 替换为 ':' (冒号) 来匹配 "Speaker 1:"
        # 2. 将 '[^\[]+' 替换为 '.*' 来匹配到行尾（假设每条发言占一行）
        #    这可以防止原表达式跨行贪婪匹配
        pattern = r'Speaker \d+:.*'
        dialogues = re.findall(pattern, content)

        # 提取不同轮次的对话
        base_name = os.path.splitext(filename)[0]

        # 修正：根据需求“2-5轮”，范围应为 range(2, 6)
        for n in range(1, 6):  # 2-5轮对话
            output_dir = output_dirs[n]
            num_lines = 2 * n  # n轮对话有2n个发言

            # 保持原来的逻辑，使用滑动窗口提取
            for i in range(0, len(dialogues) - num_lines + 1, 2):
                # 获取n轮对话（2n个发言）
                n_turn_dialogue = dialogues[i:i + num_lines]

                # 创建输出文件名
                start_turn = i // 2 + 1  # 起始轮次
                end_turn = start_turn + n - 1  # 结束轮次
                output_filename = f"{base_name}_turns{start_turn}-{end_turn}.txt"
                output_path = os.path.join(output_dir, output_filename)

                # 写入文件，每句话之间用换行符隔开
                # （因为 findall 匹配的 '.*' 不包含换行符，所以用 '\n'.join）
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write("\n".join(n_turn_dialogue))


# 使用示例
if __name__ == "__main__":
    extract_dialogues(str(DEFAULT_INPUT_FOLDER), str(DEFAULT_OUTPUT_BASE_DIR))