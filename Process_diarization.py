import ssl
from operator import truediv

import requests
import os
# 替换为你的代理信息
proxy = "http://x00957272:%40Xh200225@proxyau.huawei.com:8080/"

os.environ['HTTP_PROXY'] = proxy
os.environ['HTTPS_PROXY'] = proxy
# 创建不验证 SSL 的上下文
ssl._create_default_https_context = ssl._create_unverified_context

from huggingface_hub import snapshot_download
from huggingface_hub import login
# login(token="")

import os
import shutil
import torch
import whisper
from jiwer import wer, cer
from pyannote.audio import Pipeline, Model, Inference
from pyannote.audio.pipelines import SpeakerDiarization
from scipy.spatial.distance import cosine
from multiprocessing import Process  # 确保导入了 Process
import numpy as np
import re
import csv
from datetime import datetime
import time
from pypinyin import lazy_pinyin
from speaker_diarization_community_1 import diarize_and_split_audio
import wespeaker
from pydub import AudioSegment
import tempfile
import warnings
import subprocess
warnings.simplefilter("ignore")
# ========== 全局配置 ==========

# 配置路径（保持你原来的）
AUDIO_ROOT = "/mnt/data1/xyj/dirization/split_wav/split_wav_2_dialogue_Random_2000"  # 音频主目录
TEXT_ROOT = "/mnt/data1/xyj/VibeVoice/data/vibevoicese_gment_text_round/2_turn_dialogues"  # 文本主目录
OUTPUT_AUDIO_ROOT = "Final_Process_data/split_wav_2_dialogue_Random_Timbre_snr_10/filtered_audio"  # 过滤后音频目录
OUTPUT_TEXT_ROOT = "Final_Process_data/split_wav_2_dialogue_Random_Timbre_snr_10/filtered_text"  # 过滤后文本目录
LOG_CSV = "Final_Process_data/split_wav_2_dialogue_Random_Timbre_snr_10/processing_log.csv"  # 日志 CSV 路径

# 配置阈值（保持你原来的）
WER_THRESHOLD = 2.0
CER_THRESHOLD = 0.01
SHORT_LEN_THRESH = 9
MAX_EDITS_SHORT = 2
PINYIN_THRESH = 0.01
SIMILARITY_THRESHOLD = 0.70
SPK_DIST_THRESHOLD = 0.70

# GPU/并发控制（可调）
# 估算每个 worker 在 GPU 上需要的显存（MB）。默认 16000 MB。根据你的模型/显卡调整（例如 24000、32000 等）。
PER_PROCESS_GPU_MEM_MB = int(os.environ.get("PER_PROCESS_GPU_MEM_MB", 4000))
# 启动进程之间的间隔（秒），用于降低多个进程同时加载大模型导致的瞬时 OOM/IO 峰值。
LAUNCH_STAGGER_SEC = float(os.environ.get("LAUNCH_STAGGER_SEC", 6.0))

# 创建输出目录
os.makedirs(OUTPUT_AUDIO_ROOT, exist_ok=True)
os.makedirs(OUTPUT_TEXT_ROOT, exist_ok=True)
os.makedirs(os.path.dirname(LOG_CSV) or ".", exist_ok=True)


# ---------- 工具函数（沿用你原有实现） ----------
def collect_labels(diar):
    labels = set()
    try:
        for seg, spk in diar.itertracks(yield_label=True):
            labels.add(spk)
    except Exception:
        try:
            for turns, speaker in diar.speaker_diarization:
                labels.add(speaker)
        except Exception:
            pass
    return labels

def normalize_text(text: str) -> str:
    text = re.sub(r"[^0-9A-Za-z\u4e00-\u9fa5]", "", text)
    text = text.lower()
    return text

def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    dp = np.zeros((la + 1, lb + 1), dtype=int)
    dp[:,0] = range(la + 1)
    dp[0,:] = range(lb + 1)
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i-1] == b[j-1] else 1
            dp[i,j] = min(dp[i-1,j] + 1, dp[i,j-1] + 1, dp[i-1,j-1] + cost)
    return int(dp[la, lb])

def pinyin_sequence(text: str):
    seq = lazy_pinyin(text)
    if not seq:
        return ""
    return " ".join(seq)

def caculate_duration(wav):
    audio = AudioSegment.from_file(wav)
    duration = len(audio) / 1000.0
    return duration
def Detect_audio_duration(wav_path):
    wavs=os.listdir(wav_path)
    del_wavs=[]
    for wav in wavs:
        duration=caculate_duration(os.path.join(wav_path,wav))
        if duration <0.6:
            del_wavs.append(wav)
    for wav in del_wavs:
        os.remove(os.path.join(wav_path,wav))

def is_one_speaker(wav_path,model_wespeaker):
    Detect_audio_duration(wav_path)
    wavs=os.listdir(wav_path)
    wavs=sorted(wavs)
    for i in range(len(wavs)-1):
        wav1=os.path.join(wav_path,wavs[i])
        wav2=os.path.join(wav_path,wavs[i+1])
        similarity=model_wespeaker.compute_similarity(wav1, wav2)
        if similarity<SIMILARITY_THRESHOLD:
            return False
    return True

def pinyin_distance(ref: str, hyp: str) -> float:
    pref = pinyin_sequence(ref)
    phyp = pinyin_sequence(hyp)
    if not pref and not phyp:
        return 0.0
    if not pref or not phyp:
        return 1.0
    dist = levenshtein(pref, phyp)
    maxlen = max(len(pref), len(phyp))
    return dist / maxlen

def is_acceptable_asr(ref_raw: str, hyp_raw: str,
                      cer_threshold=0.2,
                      wer_threshold=1.0,
                      short_len_thresh=6,
                      max_edits_short=1,
                      pinyin_thresh=0.2):
    ref = normalize_text(ref_raw)
    hyp = normalize_text(hyp_raw)
    try:
        raw_cer = cer(ref, hyp)
    except Exception:
        raw_cer = float('inf')
    try:
        ref_=' '.join(ref)
        hyp_=' '.join(hyp)
        raw_wer = wer(ref_, hyp_)
    except Exception:
        raw_wer = float('inf')

    la = len(ref)
    edits = levenshtein(ref, hyp)
    pinyin_dist = pinyin_distance(ref, hyp)

    info = {
        "ref_norm": ref, "hyp_norm": hyp,
        "cer": raw_cer, "wer": raw_wer,
        "edits": edits, "len_ref": la, "pinyin_dist": pinyin_dist
    }

    if la <= short_len_thresh:
        if edits <= max_edits_short:
            info["reason"] = f"short_len_accept(edits<={max_edits_short})"
            return True, info
        if pinyin_dist <= pinyin_thresh:
            info["reason"] = f"short_len_accept(pinyin_dist<={pinyin_thresh})"
            return True, info
        if raw_cer <= max(0.5, cer_threshold):
            info["reason"] = "short_len_relaxed_cer"
            return True, info
        info["reason"] = "short_len_reject"
        return False, info

    if raw_wer < wer_threshold and raw_cer < cer_threshold:
        info["reason"] = "pass_strict"
        return True, info

    if pinyin_dist <= pinyin_thresh and raw_wer < max(wer_threshold, 0.5):
        info["reason"] = "pinyin_rescue"
        return True, info

    info["reason"] = "reject_strict"
    return False, info


# ---------- 说话人检测模型（仅加载一次，子进程内再拷贝） ----------

def init_pyannote_models(device: str):
    print("加载 pyannote 模型中...")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1",
        cache_dir="/mnt/data2/xiaoyujie/.cache",
    )
    pipeline.to(torch.device(device))
    print('加载pyannote成功')
    speaker_model = Model.from_pretrained(
        "pyannote/embedding",
    )
    speaker_model.to(torch.device(device))
    speaker_infer = Inference(speaker_model, window="whole")
    return pipeline, speaker_infer


def process_dialogue(subdir_path, subdir_name, model_whisper,model_wespeaker, device):
    logs = []
    timestamp = datetime.now().isoformat()
    transcript_id = '_'.join(a for a in subdir_name.split('_')[0:2])
    text_path = os.path.join(TEXT_ROOT, f"{transcript_id}.txt")
    if not os.path.exists(text_path):
        msg = f"缺少对应文本: {text_path}"
        logs.append({
            "timestamp": timestamp, "subdir_name": subdir_name, "wav_file": "",
            "event": "folder_error", "accepted": False, "cer": "", "wer": "",
            "edits": "", "pinyin_dist": "", "reason": "", "spk0_labels": "",
            "spk1_labels": "", "spk_dist": "", "pass_all": False, "error_msg": msg,
            "ref": "", "hyp": ""
        })
        print("❌", msg)
        return False, logs

    ref_texts = []
    with open(text_path, encoding='utf-8') as f:
        for line in f:
            if ':' in line:
                spk, content = line.split(':', 1)
                ref_texts.append({spk.strip(): content.strip()})

    try:
        for i, wav_file in enumerate(sorted(os.listdir(subdir_path))):
            if not wav_file.endswith(".wav"):
                continue

            spk_key = "Speaker 1" if "Speaker 1" in wav_file else "Speaker 2"
            if i >= len(ref_texts) or spk_key not in ref_texts[i]:
                msg = f"无参考文本: {spk_key}"
                logs.append({
                    "timestamp": datetime.now().isoformat(), "subdir_name": subdir_name, "wav_file": wav_file,
                    "event": "asr_check", "accepted": False, "cer": "", "wer": "", "edits": "",
                    "pinyin_dist": "", "reason": "", "spk0_labels": "", "spk1_labels": "", "spk_dist": "",
                    "pass_all": False, "error_msg": msg, "ref": "", "hyp": ""
                })
                print("⚠️", msg)
                return False, logs

            ref_raw = ref_texts[i][spk_key]
            # 直接调用 model.transcribe（model 不是 DataParallel）
            result = model_whisper.transcribe(os.path.join(subdir_path, wav_file), language="zh", fp16=(device != "cpu"))
            hyp_raw = result.get("text", "")
            print(f'[{subdir_name}] 对话内容：{ref_raw} -> ASR转写：{hyp_raw}')

            accepted, info = is_acceptable_asr(ref_raw=ref_raw, hyp_raw=hyp_raw,
                                               cer_threshold=CER_THRESHOLD, wer_threshold=WER_THRESHOLD,
                                               short_len_thresh=SHORT_LEN_THRESH, max_edits_short=MAX_EDITS_SHORT,
                                               pinyin_thresh=PINYIN_THRESH)

            logs.append({
                "timestamp": datetime.now().isoformat(), "subdir_name": subdir_name, "wav_file": wav_file,
                "event": "asr_check", "accepted": accepted, "cer": info.get("cer"),
                "wer": info.get("wer"), "edits": info.get("edits"), "pinyin_dist": info.get("pinyin_dist"),
                "reason": info.get("reason"), "spk0_labels": "", "spk1_labels": "", "spk_dist": "",
                "pass_all": accepted, "error_msg": "", "ref": ref_raw, "hyp": hyp_raw
            })

            if not accepted:
                print(f"❌ {wav_file} 未通过 ASR 校验")
                return False, logs

        # 说话人检测
        print(f"[{subdir_name}] 执行说话人检测...")
        chunk_files = [f for f in os.listdir(subdir_path) if f.startswith("chunk_")]
        chunk_files.sort()
        if len(chunk_files) < 2:
            msg = "找不到足够的 chunk 文件"
            logs.append({
                "timestamp": datetime.now().isoformat(), "subdir_name": subdir_name, "wav_file": "",
                "event": "speaker_check", "accepted": False, "cer": "", "wer": "",
                "edits": "", "pinyin_dist": "", "reason": "", "spk0_labels": "", "spk1_labels": "",
                "spk_dist": "", "pass_all": False, "error_msg": msg, "ref": "", "hyp": ""
            })
            print("⚠️", msg)
            return False, logs

        for i in range(0, len(chunk_files), 2):
            wav0 = os.path.join(subdir_path, chunk_files[i])
            wav1 = os.path.join(subdir_path, chunk_files[i+1])
            # #创建一个临时文件夹
            with tempfile.TemporaryDirectory(prefix=f"temp_{os.getpid()}_") as temp_folder:
                temp_wav0 = os.path.join(temp_folder, 'wav0')
                temp_wav1 = os.path.join(temp_folder, 'wav1')

                diarize_and_split_audio(wav0, temp_wav0)
                diarize_and_split_audio(wav1, temp_wav1)

                diar0 = is_one_speaker(temp_wav0, model_wespeaker)
                diar1 = is_one_speaker(temp_wav1, model_wespeaker)

                if not (diar0 and diar1):
                    msg = "multi_speaker_detected"
                    logs.append({
                        "timestamp": datetime.now().isoformat(), "subdir_name": subdir_name,
                        "wav_file": "", "event": "folder_result", "accepted": True, "cer": "", "wer": "",
                        "edits": "", "pinyin_dist": "", "reason": "", "spk0_labels": "", "spk1_labels": "",
                        "spk_dist": "", "pass_all": False, "error_msg": msg, "ref": "", "hyp": ""
                    })
                    print(f"❌ {subdir_name} 检测到多说话人")
                    return False, logs

        # 相邻音色相似度检测
        for i in range(0, len(chunk_files)-1):
            wav0 = os.path.join(subdir_path, chunk_files[i])
            wav1 = os.path.join(subdir_path, chunk_files[i+1])
            try:
                dist = model_wespeaker.compute_similarity(wav0, wav1)
            except Exception:
                dist = 1

            logs.append({
                "timestamp": datetime.now().isoformat(), "subdir_name": subdir_name,
                "wav_file": f"{chunk_files[i]}|{chunk_files[i+1]}", "event": "embedding_check",
                "accepted": False, "cer": "", "wer": "", "edits": "", "pinyin_dist": "",
                "reason": "", "spk0_labels": "", "spk1_labels": "", "spk_dist": dist,
                "pass_all": False, "error_msg": "", "ref": "", "hyp": ""
            })

            print(f"  相邻音色相似度: {dist:.3f}")
            if dist > SPK_DIST_THRESHOLD:
                msg = "speaker_too_similar"
                logs.append({
                    "timestamp": datetime.now().isoformat(), "subdir_name": subdir_name,
                    "wav_file": "", "event": "folder_result", "accepted": False, "cer": "", "wer": "",
                    "edits": "", "pinyin_dist": "", "reason": "", "spk0_labels": "",
                    "spk1_labels": "", "spk_dist": dist, "pass_all": False, "error_msg": msg,
                    "ref": "", "hyp": ""
                })
                print("  ❌ 相邻音色过于相似")
                return False, logs

        #间隔音频相似度检测
        for i in range(0, len(chunk_files) - 2):
            wav0 = os.path.join(subdir_path, chunk_files[i])
            wav1 = os.path.join(subdir_path, chunk_files[i+2])
            try:
                similarity = model_wespeaker.compute_similarity(wav0, wav1)
            except Exception:
                similarity = 0
            print(f"  间隔音色相似度: {similarity:.3f}")
            if similarity < SIMILARITY_THRESHOLD:
                msg = "speaker_not_similar"
                logs.append({
                    "timestamp": datetime.now().isoformat(), "subdir_name": subdir_name,
                    "wav_file": "", "event": "folder_result", "accepted": False, "cer": "", "wer": "",
                    "edits": "", "pinyin_dist": "", "reason": "", "spk0_labels": "",
                    "spk1_labels": "", "spk_dist": dist, "pass_all": False, "error_msg": msg,
                    "ref": "", "hyp": ""
                })
                print("  ❌ 间隔音色不相似")
                return False, logs

        # 通过 -> 复制文件
        dst_audio = os.path.join(OUTPUT_AUDIO_ROOT, subdir_name)
        shutil.copytree(subdir_path, dst_audio, dirs_exist_ok=True)
        shutil.copy(text_path, os.path.join(OUTPUT_TEXT_ROOT, os.path.basename(text_path)))
        logs.append({
            "timestamp": datetime.now().isoformat(), "subdir_name": subdir_name,
            "wav_file": "", "event": "folder_result", "accepted": True, "cer": "", "wer": "",
            "edits": "", "pinyin_dist": "", "reason": "passed_all", "spk0_labels": "",
            "spk1_labels": "", "spk_dist": "", "pass_all": True, "error_msg": "",
            "ref": "", "hyp": ""
        })
        print(f"✅ {subdir_name} 通过，已复制到目标文件夹\n")
        return True, logs

    except Exception as e:
        err_msg = str(e)
        logs.append({
            "timestamp": datetime.now().isoformat(), "subdir_name": subdir_name,
            "wav_file": "", "event": "folder_exception", "accepted": False, "cer": "", "wer": "",
            "edits": "", "pinyin_dist": "", "reason": "", "spk0_labels": "", "spk1_labels": "",
            "spk_dist": "", "pass_all": False, "error_msg": err_msg, "ref": "", "hyp": ""
        })
        print(f"❌ {subdir_name} 处理失败: {err_msg}")
        return False, logs

# ---------- worker: 每个进程独立加载模型（改为接收 gpu_id） ----------
def worker_proc(worker_id, tasks, worker_log_path, gpu_id):
    # 指定使用的设备
    gpu_count = torch.cuda.device_count()
    if gpu_count > 0 and gpu_id is not None:
        device = f"cuda:{gpu_id}"
    else:
        device = "cpu"
    print(f"[worker {worker_id}] 使用设备：{device}, 任务数：{len(tasks)}")

    # 每个进程独立加载模型（whisper + wespeaker）
    # 修复原代码的小 bug：不要重复赋值 model_wespeaker=model
    model_whisper = whisper.load_model("whisper/large-v3-turbo.pt", device=device)  # 注意：不要用 DataParallel
    model_wespeaker = wespeaker.load_model('models/wespeaker_chinese')
    try:
        model_wespeaker.set_device(device)
    except Exception:
        # 某些 wespeaker 版本可能只支持 cuda device index int
        if device.startswith("cuda"):
            model_wespeaker.set_device(int(device.split(":")[1]))

    # pipeline, speaker_infer = init_pyannote_models(device=device)
    fieldnames = [
        "timestamp", "subdir_name", "wav_file", "event",
        "accepted", "cer", "wer", "edits", "pinyin_dist", "reason",
        "spk0_labels", "spk1_labels", "spk_dist",
        "pass_all", "error_msg", "ref", "hyp"
    ]
    with open(worker_log_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for subdir_path, subdir_name in tasks:
            try:
                ok, logs = process_dialogue(subdir_path, subdir_name, model_whisper, model_wespeaker, device)
                for row in logs:
                    out = {k: row.get(k, "") for k in fieldnames}
                    writer.writerow(out)
                csvfile.flush()
            except Exception as e:
                err_msg = str(e)
                print(f"[worker {worker_id}] ❌ {subdir_name} 处理失败: {err_msg}")
                writer.writerow({
                    "timestamp": datetime.now().isoformat(),
                    "subdir_name": subdir_name, "wav_file": "",
                    "event": "worker_exception", "accepted": False,
                    "cer": "", "wer": "", "edits": "", "pinyin_dist": "",
                    "reason": "", "spk0_labels": "", "spk1_labels": "", "spk_dist": "",
                    "pass_all": False, "error_msg": err_msg, "ref": "", "hyp": ""
                })
                csvfile.flush()
    print(f"[worker {worker_id}] 完成，日志写入 {worker_log_path}")


# ---------- 获取 GPU 空闲显存（MB） ----------
def get_gpu_free_memory_mb():
    """尝试通过 nvidia-smi 获取每个 GPU 的 free memory（MB）。
       返回列表：[(gpu_id, free_mb, total_mb), ...]
       若 nvidia-smi 不可用，则退回到 torch.cuda.device_count()，free_mb=None
    """
    gpus = []
    try:
        cmd = ["nvidia-smi", "--query-gpu=memory.free,memory.total,index", "--format=csv,noheader,nounits"]
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode().strip().splitlines()
        for line in out:
            # 格式例如： "12345, 16384, 0"
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 3:
                free_mb = int(parts[0])
                total_mb = int(parts[1])
                idx = int(parts[2])
                gpus.append((idx, free_mb, total_mb))
    except Exception as e:
        # nvidia-smi 不可用或者报错，退回到 torch 设备数量（但无法得 free memory）
        gpu_count = torch.cuda.device_count()
        for i in range(gpu_count):
            gpus.append((i, None, None))
    # sort by gpu index
    gpus = sorted(gpus, key=lambda x: x[0])
    return gpus


# ---------- 主程序：动态按每卡显存创建 slot，分配任务，启动 worker ----------
if __name__ == "__main__":
    import time
    start = time.time()
    import multiprocessing as mp
    mp.set_start_method('spawn', force=True)

    all_subdirs = [
        (os.path.join(AUDIO_ROOT, d), d)
        for d in sorted(os.listdir(AUDIO_ROOT))
        if os.path.isdir(os.path.join(AUDIO_ROOT, d))
    ]

    # 1) 检测每块 GPU 的空闲显存，决定每块 GPU 可以开多少个进程（slot）
    gpu_info = get_gpu_free_memory_mb()
    gpu_slots = []  # 每个 slot 是 (gpu_id, slot_idx_on_that_gpu)
    for gpu_id, free_mb, total_mb in gpu_info:
        if free_mb is None:
            # 无法得知 free 内存时，至少在每卡启动 1 个进程
            slots = 1
        else:
            # 计算允许的进程数（至少 1）
            slots = max(1, free_mb // PER_PROCESS_GPU_MEM_MB)
            # 上限保护：不要创建非常多进程（例如上限 8）
            slots = min(int(slots), 8)
        for s in range(slots):
            gpu_slots.append((gpu_id, s))
    # 如果没有 GPU，则使用单 CPU worker
    if len(gpu_slots) == 0:
        gpu_slots = [(None, 0)]

    num_workers = min(len(gpu_slots), max(1, len(all_subdirs)))  # 不要创建超过任务数的 worker
    print(f"检测到 GPU slots: {gpu_slots}")
    print(f"计划启动 {num_workers} 个 worker（slots 数量 {len(gpu_slots)}），每个 slot 估算显存需求 {PER_PROCESS_GPU_MEM_MB} MB")

    # 2) 将任务分配给 slot（轮询分配）
    tasks_per_worker = [[] for _ in range(num_workers)]
    for idx, task in enumerate(all_subdirs):
        tasks_per_worker[idx % num_workers].append(task)

    # 3) 启动进程（每个 worker 绑定到相应的 gpu_id）
    processes = []
    worker_log_paths = []
    for wid in range(num_workers):
        slot_gpu_id, slot_idx = gpu_slots[wid % len(gpu_slots)]
        worker_log = LOG_CSV + f".worker{wid}.csv"
        worker_log_paths.append(worker_log)
        p = Process(target=worker_proc, args=(wid, tasks_per_worker[wid], worker_log, slot_gpu_id))
        p.start()
        processes.append(p)
        # stagger 启动，降低瞬时并发加载模型带来的内存/IO 峰值
        time.sleep(LAUNCH_STAGGER_SEC)

    for p in processes:
        p.join()

    # 合并 worker 日志到最终 LOG_CSV（保留 header）
    fieldnames = [
        "timestamp", "subdir_name", "wav_file", "event",
        "accepted", "cer", "wer", "edits", "pinyin_dist", "reason",
        "spk0_labels", "spk1_labels", "spk_dist",
        "pass_all", "error_msg", "ref", "hyp"
    ]
    with open(LOG_CSV, "w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()
        for worker_log in worker_log_paths:
            if not os.path.exists(worker_log):
                continue
            with open(worker_log, encoding="utf-8") as fin:
                reader = csv.DictReader(fin)
                for row in reader:
                    writer.writerow(row)

    print("\n✅ 所有任务完成")
    print(f"输出目录：{OUTPUT_AUDIO_ROOT}, {OUTPUT_TEXT_ROOT}")
    print(f"日志文件：{LOG_CSV}")

    end=time.time()
    print(f'总共耗时： {end-start} seconds')
