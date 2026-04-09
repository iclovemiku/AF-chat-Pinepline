import json
from pathlib import Path


def merge_captions_to_samples(caption_file, sample_file, output_file):
    # 1. 读取 caption 文件，构建以 filename 为 key 的查找字典
    caption_dict = {}
    print("正在加载 Caption 数据...")
    with open(caption_file, 'r', encoding='utf-8') as f_cap:
        for line in f_cap:
            if not line.strip():
                continue
            try:
                cap_data = json.loads(line)
                filename = cap_data.get("filename")
                meta_data = cap_data.get("meta_data")
                if filename and meta_data:
                    caption_dict[filename] = meta_data
            except json.JSONDecodeError:
                continue
    print(f"成功加载了 {len(caption_dict)} 条音频的 Caption 信息。")

    # 2. 读取之前提取的 50 条幻觉样本，注入 caption 数据
    processed_count = 0
    with open(sample_file, 'r', encoding='utf-8') as f_in, \
            open(output_file, 'w', encoding='utf-8') as f_out:

        for line in f_in:
            if not line.strip():
                continue

            try:
                sample = json.loads(line)

                # 创建一个新的字段来存放当前样本涉及的所有音频的元数据
                sample_audio_metadata = {}

                # 提取根目录的 id (主音频)
                main_audio_id = sample.get("id")
                if main_audio_id and main_audio_id in caption_dict:
                    sample_audio_metadata[main_audio_id] = caption_dict[main_audio_id]

                # 遍历 chat_structure，提取每一轮可能涉及的额外音频
                chat_structure = sample.get("chat_structure", {})
                for turn_name, turn_content in chat_structure.items():
                    human_audio = turn_content.get("Human", {}).get("Audio")

                    if human_audio and isinstance(human_audio, str):
                        # 处理包含多个音频的情况，例如 "A.wav, B.wav"
                        audio_files = [w.strip() for w in human_audio.split(',')]
                        for audio_file in audio_files:
                            if audio_file in caption_dict and audio_file not in sample_audio_metadata:
                                sample_audio_metadata[audio_file] = caption_dict[audio_file]

                # 将匹配到的所有音频 caption 信息作为一个新字段注入到该条样本中
                sample["audio_metadata"] = sample_audio_metadata

                # 写入新文件
                f_out.write(json.dumps(sample, ensure_ascii=False) + '\n')
                processed_count += 1

            except json.JSONDecodeError:
                continue

    print(f"合并完成！共处理了 {processed_count} 条样本，结果已保存至 {output_file}。")


REPO_ROOT = Path(__file__).resolve().parents[2]
AFCHAT_DATA_DIR = REPO_ROOT / "data" / "afchat"


# 使用示例
# caption_metadata.jsonl 是包含你上面提供的数据的文件
# hallucinated_samples.jsonl 是上一步提取出的样本
# merged_output.jsonl 是最终注入 caption 后的输出文件
merge_captions_to_samples(
    caption_file=str(AFCHAT_DATA_DIR / "metadata" / "sis_caps_gemini_pure_2.jsonl"),
    sample_file=str(AFCHAT_DATA_DIR / "datasets" / "filtered" / "no_hallucinated_samples.jsonl"),
    output_file=str(AFCHAT_DATA_DIR / "datasets" / "filtered" / "no_hallucinated_merged_output.jsonl")
)