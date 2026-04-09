import json
import os
from pathlib import Path
from mutagen.wave import WAVE
from mutagen.mp3 import MP3


def get_audio_duration(file_path):
    """获取音频时长（秒）"""
    try:
        if not os.path.exists(file_path):
            return 0

        # 根据后缀判断格式，这里以 WAV 为例
        if file_path.lower().endswith('.wav'):
            audio = WAVE(file_path)
        elif file_path.lower().endswith('.mp3'):
            audio = MP3(file_path)
        else:
            return 0

        return audio.info.length
    except Exception as e:
        print(f"读取文件 {file_path} 出错: {e}")
        return 0


def format_seconds(seconds):
    """将秒数转换为 时:分:秒"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def count_total_duration(jsonl_path, audio_dir):
    total_seconds = 0
    unique_audios = set()  # 用来去重，防止同一个音频重复统计
    file_count = 0

    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue

            data = json.loads(line)
            chat_structure = data.get("chat_structure", {})

            for turn in chat_structure.values():
                # 检查 Human 侧是否有音频
                human_data = turn.get("Human", {})
                audio_field = human_data.get("Audio")

                # 过滤 null 和 空字符串
                if audio_field and isinstance(audio_field, str):
                    # 处理可能存在的多个音频（按逗号分割）
                    audio_files = [a.strip() for a in audio_field.split(',')]

                    for audio_name in audio_files:
                        if audio_name and audio_name not in unique_audios:
                            file_path = os.path.join(audio_dir, audio_name)
                            duration = get_audio_duration(file_path)

                            if duration > 0:
                                total_seconds += duration
                                unique_audios.add(audio_name)
                                file_count += 1

    print("-" * 30)
    print(f"统计结果:")
    print(f"成功读取的唯一音频数: {file_count}")
    print(f"总时长（秒）: {total_seconds:.2f} s")
    print(f"总时长（格式化）: {format_seconds(total_seconds)}")
    print("-" * 30)


# --- 配置路径 ---
REPO_ROOT = Path(__file__).resolve().parents[3]
AFCHAT_DATA_DIR = REPO_ROOT / "data" / "afchat"
JSONL_FILE = str(AFCHAT_DATA_DIR / "datasets" / "af_chat_Gemini_Final_Narrative_16_filtered_train.jsonl")  # 替换成你的文件名
AUDIO_FOLDER = "/mnt/data1/xyj/dirization/聚类数据/audio_16k_mono"  # 替换成你的音频目录

if __name__ == "__main__":
    count_total_duration(JSONL_FILE, AUDIO_FOLDER)