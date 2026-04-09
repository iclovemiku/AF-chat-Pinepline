import os
import gzip
import numpy as np
import torch
import librosa
import json
from transformers import ClapModel, ClapProcessor
from tqdm import tqdm


# ================= 配置区域 =================
# 1. 输入音频文件夹路径 (请修改为你存放 MP3/WAV 的文件夹)
INPUT_AUDIO_FOLDER = "/mnt/data1/xyj/dirization/聚类数据/AudioMCQ"

# 2. 输出向量文件夹路径 (生成的 .npy 文件存放在这里)
OUTPUT_VECTOR_FOLDER = "/mnt/data1/xyj/dirization/聚类数据/音频向量"

DIR_VECTORS = os.path.join(OUTPUT_BASE_DIR, "vectors")  # 存放 .gz.npy
DIR_METADATA = os.path.join(OUTPUT_BASE_DIR, "metadata")  # 存放 .json

SHARD_SIZE = 5000
MODEL_NAME = "./models/laion--clap-htsat-unfused"


# ===========================================

def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def scan_existing_output(vec_dir, meta_dir):
    """
    分别扫描两个文件夹：
    1. 去 vectors 文件夹看当前排号到了多少 (确定 start_index)
    2. 去 metadata 文件夹看哪些文件已经记录过了 (确定 processed_paths)
    """
    max_id = -1
    processed_paths = set()

    # --- 1. 扫描向量文件夹确定编号 ---
    if os.path.exists(vec_dir):
        print(f"=== 正在扫描向量目录: {vec_dir} ===")
        for f in os.listdir(vec_dir):
            if f.startswith("part-") and f.endswith(".gz.npy"):
                try:
                    num_part = int(re.findall(r'\d+', f)[0])
                    if num_part > max_id:
                        max_id = num_part
                except:
                    pass

    # --- 2. 扫描元数据文件夹确定已处理文件 ---
    if os.path.exists(meta_dir):
        print(f"=== 正在扫描元数据目录: {meta_dir} ===")
        for f in os.listdir(meta_dir):
            if f.startswith("part-") and f.endswith(".json"):
                json_path = os.path.join(meta_dir, f)
                try:
                    with open(json_path, 'r', encoding='utf-8') as jf:
                        data = json.load(jf)
                        if isinstance(data, list):
                            processed_paths.update(data)
                except Exception as e:
                    print(f"[Warn] 读取 {f} 失败: {e}")

    start_index = max_id + 1
    print(f">>> 当前最大编号: {max_id} -> 本次从 part-{start_index:05d} 开始")
    print(f">>> 已过滤历史文件: {len(processed_paths)} 个")

    return start_index, processed_paths


def save_shard(vectors, metadata, shard_index, vec_dir, meta_dir):
    if not vectors: return

    # --- 1. 保存向量到 vectors 文件夹 ---
    matrix = np.array(vectors, dtype=np.float32)
    vec_filename = f"part-{shard_index:05d}.gz.npy"
    vec_filepath = os.path.join(vec_dir, vec_filename)

    # with gzip.open(vec_filepath, 'wb') as f:
    #     np.save(f, matrix)
    vec_filename = f"part-{shard_index:05d}.npy"  # 去掉 .gz
    vec_filepath = os.path.join(output_folder, vec_filename)
    np.save(vec_filepath, matrix)

    # --- 2. 保存映射到 metadata 文件夹 ---
    meta_filename = f"part-{shard_index:05d}.json"
    meta_filepath = os.path.join(meta_dir, meta_filename)

    with open(meta_filepath, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\n[Save] 分片 {shard_index} 已保存")
    print(f"       向量 -> {vec_filepath}")
    print(f"       索引 -> {meta_filepath}")


def main():
    # 确保两个子文件夹都存在
    if not os.path.exists(DIR_VECTORS): os.makedirs(DIR_VECTORS)
    if not os.path.exists(DIR_METADATA): os.makedirs(DIR_METADATA)

    # === 1. 初始化检查 ===
    shard_counter, processed_files_set = scan_existing_output(DIR_VECTORS, DIR_METADATA)

    device = get_device()
    print(f"=== 使用设备: {device} ===")

    try:
        processor = ClapProcessor.from_pretrained(MODEL_NAME)
        model = ClapModel.from_pretrained(MODEL_NAME, use_safetensors=False).to(device)
        print(">>> 模型加载成功")
    except Exception as e:
        print(f"模型加载失败: {e}")
        return

    # === 2. 递归扫描输入文件 ===
    if not os.path.exists(INPUT_AUDIO_FOLDER):
        print("错误: 输入文件夹不存在")
        return

    print(f"=== 正在递归扫描输入: {INPUT_AUDIO_FOLDER} ===")

    supported = ('.mp3', '.wav', '.flac', '.ogg', '.m4a')
    all_audio_paths = []

    for root, dirs, files in os.walk(INPUT_AUDIO_FOLDER):
        for file in files:
            if file.lower().endswith(supported):
                full_path = os.path.join(root, file)
                abs_path = os.path.abspath(full_path)

                # 查重逻辑
                if abs_path not in processed_files_set:
                    all_audio_paths.append(abs_path)

    all_audio_paths.sort()

    print(f"=== 扫描统计 ===")
    print(f"   本次需处理: {len(all_audio_paths)}")
    print(f"   历史已处理: {len(processed_files_set)}")

    if len(all_audio_paths) == 0:
        print(">>> 所有文件均已存在，无需处理！")
        return

    vector_buffer = []
    metadata_buffer = []

    # === 3. 循环处理 ===
    for file_abs_path in tqdm(all_audio_paths, desc="Converting"):
        try:
            # 读取音频
            audio_array, _ = librosa.load(file_abs_path, sr=48000, duration=10.0)
            if len(audio_array) == 0: continue

            # 预处理
            inputs = processor(audio=audio_array, sampling_rate=48000, return_tensors="pt").to(device)

            # 推理
            with torch.no_grad():
                outputs = model.get_audio_features(**inputs)
                embedding = outputs.squeeze().cpu().numpy()

            # 存入缓存
            vector_buffer.append(embedding)
            metadata_buffer.append(file_abs_path)

        except Exception as e:
            fname = os.path.basename(file_abs_path)
            print(f"\n[Error] {fname}: {e}")
            continue

        # 分片保存
        if len(vector_buffer) >= SHARD_SIZE:
            save_shard(vector_buffer, metadata_buffer, shard_counter, DIR_VECTORS, DIR_METADATA)
            vector_buffer = []
            metadata_buffer = []
            shard_counter += 1

    # 保存最后剩余
    if vector_buffer:
        save_shard(vector_buffer, metadata_buffer, shard_counter, DIR_VECTORS, DIR_METADATA)

    print("\n=== 全部完成 ===")
    print(f"向量文件在: {os.path.abspath(DIR_VECTORS)}")
    print(f"映射文件在: {os.path.abspath(DIR_METADATA)}")


if __name__ == "__main__":
    main()