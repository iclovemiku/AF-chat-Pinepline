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
login(token="")

import pandas as pd
import yt_dlp
import os
import subprocess
import sys
import time
import random
# ================= 配置区域 =================
csv_file = "/mnt/data1/xyj/dirization/AudioSetCaps/datasets--baijs--AudioSetCaps/snapshots/683e2487c9c9435fd0a8dcb04874cb377c6169d6/Dataset/YouTube-8M_AudioSetCaps_caption.csv"  # 你的文件名
output_dir = "AudioSetCaps/downloaded_audios"  # 保存文件夹
cookie_path = "cookies.txt"  # 确保这个文件在旁边



# 你的代理
PROXY_URL = "http://x00957272:%40Xh200225@proxyau.huawei.com:8080/"

# ================= 🛡️ 环境大一统初始化 =================

# 1. 注入代理 (给 Python 和 FFmpeg)
os.environ["http_proxy"] = PROXY_URL
os.environ["https_proxy"] = PROXY_URL
os.environ["HTTP_PROXY"] = PROXY_URL
os.environ["HTTPS_PROXY"] = PROXY_URL
os.environ["no_proxy"] = "localhost,127.0.0.1"

# 2. 注入 Node.js (给 yt-dlp 解密用)
# 自动找到当前 conda 环境的 bin 目录
current_env_bin = os.path.join(sys.prefix, 'bin')
os.environ["PATH"] = current_env_bin + os.pathsep + os.environ.get("PATH", "")

if not os.path.exists(output_dir):
    os.makedirs(output_dir)
if not os.path.exists(cookie_path):
    print("❌ 致命错误: 找不到 cookies.txt！必须要有 cookies 才能过机器人验证。")
    sys.exit(1)

print(f"📄 读取任务: {csv_file}")
df = pd.read_csv(csv_file)
total_count = len(df)
print(f"🚀 开始任务 (Web模式 + Cookies + Node.js)")


# ================= 🛠️ 核心函数 =================

def cut_and_convert(full_path, output_path, start, end):
    """ 本地切割转码 """
    duration = end - start
    try:
        cmd = [
            'ffmpeg', '-y',
            '-ss', str(start),
            '-t', str(duration),
            '-i', full_path,
            '-vn',
            '-acodec', 'pcm_s16le',
            '-ar', '16000',
            '-ac', '1',
            '-loglevel', 'error',
            output_path
        ]
        subprocess.run(cmd, check=True)
        return True
    except Exception as e:
        return False


def process_single_video(video_id, start, end, final_path):
    temp_full_path = os.path.join(output_dir, f"temp_{video_id}")

    ydl_opts = {
        # 回归标准 Web 模式，这样 cookies 才会生效！
        'format': 'bestaudio/best',
        'outtmpl': temp_full_path + '.%(ext)s',

        'quiet': True,
        'no_warnings': True,
        'nocheckcertificate': True,

        # 🔥 关键点1：必须挂载 cookies，这是过"Sign in"验证的唯一办法
        'cookiefile': cookie_path,

        # 🔥 关键点2：既然装了 Node.js，就用原生下载器处理 HLS，避免 FFmpeg 代理问题
        'hls_prefer_native': True,

        # 注意：这里【删除】了 extractor_args android 的配置
        # 因为我们要用默认的 Web 客户端来配合 Cookies 工作
    }

    downloaded_file = None

    try:
        # 下载
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
            if 'requested_downloads' in info:
                downloaded_file = info['requested_downloads'][0]['filepath']
            else:
                downloaded_file = f"{temp_full_path}.{info['ext']}"

        if not downloaded_file or not os.path.exists(downloaded_file):
            return "DOWNLOAD_FAIL"

        # 切割
        if cut_and_convert(downloaded_file, final_path, start, end):
            if os.path.exists(downloaded_file):
                os.remove(downloaded_file)
            return "SUCCESS"
        else:
            if os.path.exists(downloaded_file):
                os.remove(downloaded_file)
            return "CONVERT_FAIL"

    except Exception as e:
        # 清理
        if downloaded_file and os.path.exists(downloaded_file):
            try:
                os.remove(downloaded_file)
            except:
                pass

        err = str(e)
        if "Video unavailable" in err:
            return "UNAVAILABLE"
        elif "Sign in" in err:
            # 如果带了 cookie 还报 sign in，说明 cookie 可能过期了，或者账号被临时风控
            return "COOKIE_FAIL"
        else:
            return f"ERROR: {err[:50]}"


# ================= 🔄 主循环 =================

success_count = 0
skip_count = 0
fail_count = 0

for index, row in df.iterrows():
    raw_id = row['id']
    try:
        parts = raw_id.rsplit('_', 2)
        if len(parts) != 3: continue
        video_id, start_time, end_time = parts[0], float(parts[1]), float(parts[1]) + float(parts[2])
    except:
        continue

    final_wav_path = os.path.join(output_dir, f"{raw_id}.wav")

    # 断点续传
    if os.path.exists(final_wav_path) and os.path.getsize(final_wav_path) > 1000:
        # print(f"[{index}] 跳过已存在")
        success_count += 1
        continue

    print(f"[{index}/{total_count}] {video_id} ... ", end="", flush=True)

    status = process_single_video(video_id, start_time, end_time, final_wav_path)

    if status == "SUCCESS":
        print("✅ 成功")
        success_count += 1
        # ⚠️ 关键：成功后随机休眠 1-3 秒，防止请求过快被再次封 IP
        time.sleep(random.uniform(1, 3))

    elif status == "UNAVAILABLE":
        print("⏭️  已删")
        skip_count += 1
    elif status == "COOKIE_FAIL":
        print("❌ Cookie无效 (需要更新cookies.txt)")
        # 如果连续出现 cookie fail，建议 break 检查
    else:
        print(f"❌ {status}")
        fail_count += 1

print("=" * 50)
print(f"统计: 成功 {success_count}, 跳过 {skip_count}, 失败 {fail_count}")