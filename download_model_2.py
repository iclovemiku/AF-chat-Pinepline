import ssl
from operator import truediv

import requests
import os
# 替换为你的代理信息
proxy = "http://x00957272:%40Xh200225@proxyau.huawei.com:8080/"

# === 你的代理配置 (直接硬编码在这里) ===
# 注意：一定要原封不动地保留这个地址
PROXY_URL = "http://x00957272:%40Xh200225@proxyau.huawei.com:8080/"

# === 关键步骤：在代码运行最开始，强制注入系统环境变量 ===
# 这样不仅 Python 走代理，Python 调用的 FFmpeg 子进程也会被迫走代理
os.environ["http_proxy"] = PROXY_URL
os.environ["https_proxy"] = PROXY_URL
os.environ["HTTP_PROXY"] = PROXY_URL
os.environ["HTTPS_PROXY"] = PROXY_URL
os.environ["no_proxy"] = "localhost,127.0.0.1"

print(f"🚀 [环境变量强制代理模式] 代理已注入: {PROXY_URL}")
# 创建不验证 SSL 的上下文
ssl._create_default_https_context = ssl._create_unverified_context

from huggingface_hub import snapshot_download
from huggingface_hub import login
login(token="")

import yt_dlp
import os
import subprocess
import sys

# === 1. 强力注入代理 ===
PROXY_URL = "http://x00957272:%40Xh200225@proxyau.huawei.com:8080/"
os.environ["http_proxy"] = PROXY_URL
os.environ["https_proxy"] = PROXY_URL
os.environ["HTTP_PROXY"] = PROXY_URL
os.environ["HTTPS_PROXY"] = PROXY_URL
os.environ["no_proxy"] = "localhost,127.0.0.1"

# === 2. 🔥 核心修复：强制修复 Node.js 路径 🔥 ===
# 获取当前 Conda 环境的 bin 目录
current_env_bin = os.path.join(sys.prefix, 'bin')
# 强制将其加入系统 PATH 的最前面
os.environ["PATH"] = current_env_bin + os.pathsep + os.environ.get("PATH", "")

print(f"🔧 [环境修复] 已强制将 PATH 指向: {current_env_bin}")
try:
    # 自检：确认 node 是否真的能被调用
    node_version = subprocess.check_output(["node", "-v"], text=True).strip()
    print(f"✅ 检测到 Node.js 版本: {node_version} (问题已解决！)")
except Exception as e:
    print(f"❌ 依然找不到 Node.js: {e}")
    print("⚠️ 请务必先运行: conda install -c conda-forge nodejs")
    # 如果找不到，脚本可能会失败，但我们继续尝试

import yt_dlp
import os
import subprocess

# === 1. 代理配置 ===
PROXY_URL = "http://x00957272:%40Xh200225@proxyau.huawei.com:8080/"
os.environ["http_proxy"] = PROXY_URL
os.environ["https_proxy"] = PROXY_URL

# === 2. 目标 ===
video_id = "9eUrEyAR3xk"
start_time = 84.0
end_time = 94.0

print(f"🚀 开始测试: {video_id}")

# 临时文件
temp_full = f"temp_{video_id}"
final_wav = f"final_{video_id}.wav"

ydl_opts = {
    'format': 'bestaudio[ext=m4a]/bestaudio/best',  # 优先下载 m4a (Android 友好格式)
    'outtmpl': temp_full + '.%(ext)s',
    'quiet': False,
    'verbose': True,  # 开启日志

    # 忽略证书
    'nocheckcertificate': True,

    # ❌ 关键修改：【去掉】cookiefile
    # 'cookiefile': 'cookies.txt',

    # 🔥 核心：强制伪装成 Android 手机
    # 这通常能直接绕过 n-challenge，不需要 Node.js，也不需要 Cookies
    'extractor_args': {
        'youtube': {
            'player_client': ['android']
        }
    }
}


def cut_locally(full_path, out_path, s, e):
    print("✂️ 正在切割...")
    try:
        cmd = [
            'ffmpeg', '-y', '-ss', str(s), '-t', str(e - s),
            '-i', full_path, '-vn', '-acodec', 'pcm_s16le',
            '-ar', '16000', '-ac', '1', '-loglevel', 'error',
            out_path
        ]
        subprocess.run(cmd, check=True)
        return True
    except:
        return False


try:
    print("⬇️ 正在尝试 Android 免登录下载...")
    downloaded_path = None

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
        if 'requested_downloads' in info:
            downloaded_path = info['requested_downloads'][0]['filepath']
        else:
            downloaded_path = f"{temp_full}.{info['ext']}"

    if downloaded_path and os.path.exists(downloaded_path):
        print(f"✅ 下载成功！文件大小: {os.path.getsize(downloaded_path)}")
        if cut_locally(downloaded_path, final_wav, start_time, end_time):
            print(f"🎉 成功！最终文件: {final_wav}")
            if os.path.exists(downloaded_path):
                os.remove(downloaded_path)
    else:
        print("❌ 下载失败")

except Exception as e:
    print(f"❌ 异常: {e}")