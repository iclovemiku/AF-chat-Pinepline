"""
必须在 import datasets / huggingface_hub 之前调用，否则 HF_HUB_* 常量已按默认（如 10s）冻结。

用法：在入口脚本最顶部：

    import hf_connectivity
    hf_connectivity.configure_hf_hub_early()

直连官方 Hub：  HF_USE_MIRROR=0 python ...
或自行设置：    HF_ENDPOINT=https://huggingface.co
"""

from __future__ import annotations

import os


def configure_hf_hub_early() -> None:
    # 镜像（中国大陆等网络常用）；设 HF_USE_MIRROR=0 可关闭默认镜像
    use_mirror = os.environ.get("HF_USE_MIRROR", "1").strip().lower()
    if use_mirror in ("1", "true", "yes", "on"):
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    # huggingface_hub 默认仅 10s，大 parquet/音频极易超时
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "600")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "120")
