import os

# ==========================================
# 🛑 第一步：必须在导入任何库之前，先设置环境变量！
# ==========================================
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

proxy = "http://x00957272:%40Xh200225@proxyau.huawei.com:8080/"
os.environ['HTTP_PROXY'] = proxy
os.environ['HTTPS_PROXY'] = proxy

# ==========================================
# 第二步：现在再导入其他的库
# ==========================================
import requests
import urllib3
from huggingface_hub import snapshot_download

# ==========================================
# 第三步：强制关闭 SSL 验证与警告 (猴子补丁)
# ==========================================
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

old_request = requests.Session.request
def new_request(self, method, url, **kwargs):
    kwargs['verify'] = False
    return old_request(self, method, url, **kwargs)
requests.Session.request = new_request

# ==========================================
# 第四步：直接下载模型
# ==========================================
print("准备通过镜像站下载模型...")

model_dir = snapshot_download(
    repo_id='google/gemma-4-E4B-it',
    revision='main',
    repo_type='model',
    cache_dir='/mnt/data1/xyj/ollama_models'
)

print(f"🎉 模型已成功下载至: {model_dir}")

