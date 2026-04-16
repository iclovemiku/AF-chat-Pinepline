import json
import os
import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_FILE = REPO_ROOT / "data" / "dialogue_generation" / "source_jsonl" / "000080.jsonl"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "dialogue_generation" / "output_dialogues"


def convert_jsonl_to_separate_files(input_jsonl_file, output_directory):
    """
    读取 JSONL 文件，将每一行（每段对话）
    解析并保存到一个单独的 TXT 文件中。
    若 output_directory 中已有 txt 文件，则在原有编号上继续递增。
    """
    print(f"开始处理文件: {input_jsonl_file}")

    # 1. 确保输出目录存在
    os.makedirs(output_directory, exist_ok=True)
    print(f"输出目录 '{output_directory}' 已准备就绪。")

    # 2. 检查已存在的 txt 文件，找到最大的编号
    existing_files = [
        f for f in os.listdir(output_directory)
        if re.match(r'^\d+\.txt$', f)
    ]
    if existing_files:
        existing_numbers = [int(re.match(r'^(\d+)\.txt$', f).group(1)) for f in existing_files]
        file_counter = max(existing_numbers) + 1
        print(f"检测到已有 {len(existing_files)} 个文件，将从 {file_counter}.txt 开始命名。")
    else:
        file_counter = 1
        print("未检测到现有 .txt 文件，将从 1.txt 开始命名。")

    # 3. 处理 JSONL 文件
    try:
        with open(input_jsonl_file, 'r', encoding='utf-8') as f_in:
            for line_number, line in enumerate(f_in, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                    conversation_turns = data.get("data", [])
                    current_dialogue_lines = []

                    for turn in conversation_turns:
                        role = turn.get("role")
                        content_list = turn.get("content", [])
                        if not content_list:
                            continue

                        content_item = content_list[0]
                        transcript = ""
                        speaker_label = ""

                        if role == "user":
                            speaker_label = "Speaker 1:"
                            audio_data = content_item.get("audio", {})
                            transcript = audio_data.get("transcript", "")
                        elif role == "assistant":
                            speaker_label = "Speaker 2:"
                            audio_text_data = content_item.get("audio_text_interleave", {})
                            transcript = audio_text_data.get("transcript", "")

                        if transcript:
                            current_dialogue_lines.append(f"{speaker_label} {transcript}")

                    if current_dialogue_lines:
                        conversation_block = "\n".join(current_dialogue_lines)
                        output_filename = f"{file_counter}.txt"
                        output_filepath = os.path.join(output_directory, output_filename)

                        with open(output_filepath, 'w', encoding='utf-8') as f_out:
                            f_out.write(conversation_block)

                        print(f"已创建文件: {output_filepath}")
                        file_counter += 1

                except json.JSONDecodeError:
                    print(f"警告: 第 {line_number} 行 JSON 格式错误，已跳过。")
                except KeyError as e:
                    print(f"警告: 第 {line_number} 行缺少键 {e}，已跳过。")
                except Exception as e:
                    print(f"警告: 处理第 {line_number} 行时发生未知错误: {e}，已跳过。")

        total_new_files = file_counter - 1 - (max(existing_numbers) if existing_files else 0)
        print(f"\n处理完成！新建了 {total_new_files} 个文件。")

    except FileNotFoundError:
        print(f"错误: 输入文件 {input_jsonl_file} 未找到。")
    except Exception as e:
        print(f"发生严重错误: {e}")


# --- 使用示例 ---
if __name__ == "__main__":
    INPUT_FILE = DEFAULT_INPUT_FILE
    OUTPUT_DIR = DEFAULT_OUTPUT_DIR
    convert_jsonl_to_separate_files(str(INPUT_FILE), str(OUTPUT_DIR))
