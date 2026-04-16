# Local API Logger Quickstart

## 位置

`local_api_logger` 当前位于：

```text
scripts/afchat/api/local_api_logger/
```

它是一个轻量的本地日志工具，用来记录 LLM API 调用：

- 请求/响应内容
- token 使用量
- 调用耗时
- 成功率
- 按模型和用户聚合的统计

## 当前仓库里的实际入口

本仓库里没有独立的 `main.py` 示例文件。最接近的最小入口是：

```text
scripts/afchat/api/print_api_stats.py
```

它会直接调用：

```python
from local_api_logger import print_stats_summary

print_stats_summary()
```

如果你想看真实集成方式，可以参考这些脚本：

- `scripts/afchat/api/af_chat_inference.py`
- `scripts/afchat/api/api_select_800test.py`
- `scripts/afchat/api/run_judge_gemini.py`

这些文件都使用了：

```python
from local_api_logger import wrap_requests_call
```

## 最小集成示例

在与 `local_api_logger/` 同级的脚本目录下，或将该目录加入 `PYTHONPATH` 后，可以这样使用：

```python
from local_api_logger import wrap_requests_call, print_recent_calls

API_URL = "https://your-api.example/v1/chat/completions"
API_KEY = "sk-your-key"
MODEL = "your-model"

headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {API_KEY}",
}

payload = {
    "model": MODEL,
    "messages": [{"role": "user", "content": "你好"}],
    "stream": True,
}

stream = wrap_requests_call(
    model=MODEL,
    url=API_URL,
    headers=headers,
    payload=payload,
    user="demo-user",
    verify=False,
)

for line in stream:
    print(line, end="", flush=True)

print_recent_calls(model=MODEL, limit=1)
```

## 非流式调用

```python
from local_api_logger import wrap_requests_call

response = wrap_requests_call(
    model="your-model",
    url=API_URL,
    headers=headers,
    payload={
        "model": "your-model",
        "messages": [{"role": "user", "content": "介绍一下你自己"}],
        "stream": False,
    },
    user="demo-user",
)
```

## 手动记录

如果你已有自己的请求逻辑，也可以只用记录能力：

```python
from local_api_logger import log_completion
import requests

response = requests.post(API_URL, headers=headers, json=payload).json()

log_completion(
    model="your-model",
    request_data=payload,
    response_data=response,
    user="demo-user",
)
```

## 查看统计

```python
from local_api_logger import print_recent_calls, print_stats_summary, export_to_csv

print_recent_calls(limit=5)
print_stats_summary()
export_to_csv("api_stats.csv")
```

## 日志目录

默认日志会写入脚本当前工作目录下的 `api_logs/`：

```text
api_logs/
├── calls/
└── stats/
```

可以自定义日志目录：

```python
from local_api_logger import set_log_dir

set_log_dir("/custom/path/to/logs")
```

## 注意事项

1. `from local_api_logger import ...` 依赖 `local_api_logger/` 对当前脚本可见。
2. 这个仓库里的 API 脚本默认通过“与包同目录”方式运行，因此无需额外安装。
3. 若你把该包复制到别的项目，确保它位于脚本同级目录，或把它加入 `PYTHONPATH`。
