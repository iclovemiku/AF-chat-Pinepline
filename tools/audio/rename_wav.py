import os


def rename_audio_files_in_subfolders(main_folder_path):
    """
    遍历指定主文件夹下的所有子文件夹，并重命名其中的音频文件。

    原始命名格式: chunk_XXX_SPEAKERX_START_END.wav
    新的命名格式: INDEX_SPEAKERX.wav (例如: 0_SPEAKER0.wav, 1_SPEAKER1.wav)
    """
    # 检查主文件夹是否存在
    if not os.path.isdir(main_folder_path):
        print(f"错误：文件夹 '{main_folder_path}' 不存在。")
        return

    print(f"开始处理文件夹: {main_folder_path}")

    # 遍历主文件夹下的所有项目
    for subfolder_name in os.listdir(main_folder_path):
        subfolder_path = os.path.join(main_folder_path, subfolder_name)

        # 确保当前项目是文件夹
        if os.path.isdir(subfolder_path):
            print(f"\n进入子文件夹: {subfolder_path}")

            # 获取所有.wav文件并进行自然排序
            # 文件名中的 chunk_000, chunk_001 可以保证默认排序的正确性
            try:
                wav_files = sorted([f for f in os.listdir(subfolder_path) if f.endswith('.wav')])
            except Exception as e:
                print(f"读取文件列表时出错: {e}")
                continue

            if not wav_files:
                print(" -> 此文件夹中没有找到 .wav 文件。")
                continue

            # 遍历并重命名文件
            for index, old_filename in enumerate(wav_files):
                try:
                    # 分割文件名以提取 SPEAKER ID
                    # 例如: 'chunk_000_SPEAKER0_0_5801.wav' -> ['chunk', '000', 'SPEAKER0', '0', '5801.wav']
                    parts = old_filename.split('_')
                    if len(parts) > 2:
                        speaker_id = parts[2]  # 获取 'SPEAKER0' 或 'SPEAKER1'

                        # 构建新的文件名
                        new_filename = f"{index}_{speaker_id}.wav"

                        # 获取完整的文件路径
                        old_filepath = os.path.join(subfolder_path, old_filename)
                        new_filepath = os.path.join(subfolder_path, new_filename)

                        # 执行重命名
                        os.rename(old_filepath, new_filepath)
                        print(f"  成功: '{old_filename}' -> '{new_filename}'")
                    else:
                        print(f"  跳过: '{old_filename}' (文件名格式不符合预期)")

                except Exception as e:
                    print(f"  处理文件 '{old_filename}' 时出错: {e}")

    print("\n所有操作完成！")


# --- 使用说明 ---
# 1. 将下面的路径替换成你的实际主文件夹路径
#    Windows 示例: 'C:\\Users\\YourUser\\Desktop\\MyAudio'
#    macOS/Linux 示例: '/home/youruser/audio_files'
main_directory = r"/mnt/data1/xyj/dirization/Final_Process_data/split_wav_2_dialogue_Random_Timbre_snr_10/filtered_audio"

# 2. 运行脚本
rename_audio_files_in_subfolders(main_directory)