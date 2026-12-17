# Ch 24 Server API 与 API JSON：队列、历史、上传与 WebSocket

> **目标**：把 ComfyUI 当成本机 HTTP + WebSocket 服务使用；区分 UI workflow JSON 与 API prompt 格式；掌握 `/prompt`、`/queue`、`/history`、`/view`、`/upload/image`、`/interrupt`、`/object_info`、`/ws` 的职责；能提交工作流、上传输入、轮询或通过 WebSocket 监控进度、下载输出，并知道如何安全地暴露本机服务。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15）、`server.py` 源码与 docs.comfy.org 在 2026-12-17 的 Server API 页面为基线。本机没有运行中的 ComfyUI server；本章 Python 示例已通过 `py_compile` 语法检查，但**未在本机实测，理论预期行为**，请按文中的验证步骤在你自己的实例上执行。

## 为什么需要这个？

界面里的每一次点击 Run，前端都在调用 ComfyUI 的 HTTP 与 WebSocket API：把节点图 POST 到 `/prompt`，通过 `/ws` 接收进度，完成后从 `/history` 和 `/view` 取回文件。理解这层协议，才能做三件事：

- **自动化**：把固定工作流接进脚本、批处理或应用，而不是让脚本模拟点击浏览器。
- **可观测**：知道任务是在排队、运行、缓存命中，还是已经出错；能从 `prompt_id` 追到输出文件。
- **可排错**：区分“提交格式错了”“校验失败”“队列阻塞”“执行时 OOM”，不会把所有失败都当成模型问题。

ComfyUI 的本地 Server API 与官方新版 Comfy API v2 / SDK 不是同一层：前者是本机实例暴露的完整 REST + WebSocket 表面，后者是带版本兼容承诺的 Cloud/API Proxy 接口。本章先把本机 raw Server API 讲清楚，Ch 25 再基于它做批处理流水线。

## 先建立直觉

把 ComfyUI server 想成一个带取餐号的本地后厨：

```
浏览器或脚本
   │  POST /prompt {prompt, client_id}      ← 交订单，立即返回 prompt_id + 队列号
   ▼
ComfyUI Server（默认 127.0.0.1:8188，aiohttp）
   ├── 队列：queue_running / queue_pending  ← GET /queue 查看
   ├── 执行器：按节点依赖依次执行，命中缓存可跳过
   ├── WebSocket /ws?clientId=...          ← 进度、当前节点、错误、缓存命中
   ├── 历史：GET /history/{prompt_id}      ← 完成后记录 outputs 元数据
   ├── 文件：GET /view?filename=...&type=  ← 取回输出/输入/临时文件
   ├── 上传：POST /upload/image            ← 把输入图写进 input/
   └── 节点定义：GET /object_info          ← 查节点输入、输出、下拉候选
```

几个术语：

- **工作流图（prompt）**：提交给 `/prompt` 的 API 格式节点图，不是前端保存的 UI workflow JSON。
- **`prompt_id`**：一次提交的唯一标识。服务器生成并返回；v0.49.0 也允许客户端在请求中提供合法 UUID，但通常让服务器生成更省事。
- **`client_id`**：客户端标识，随 `/prompt` 提交并用于 WebSocket 连接，帮助关联同一客户端的预览/消息。
- **队列状态**：`/queue` 返回 `queue_running` 与 `queue_pending`；它们不是历史记录。
- **历史记录**：任务完成后，`/history/{prompt_id}` 保存节点输出元数据（如 `images` 数组），`/view` 再用这些元数据取二进制文件。

## API prompt 格式：UI JSON 不能直接提交

前端保存的 workflow 是给画布用的；`/prompt` 要的是 API 格式。官方 Workflow API Format 文档给出的核心差异：

| 维度 | UI workflow JSON | API prompt JSON |
| --- | --- | --- |
| 产生方式 | `File → Save` / `Ctrl+S`；`File → Export` | `Export (API)`；文档也写作 `File → Export Workflow (API)` |
| 顶层 | 含 `nodes`、`links`、`groups`、`extra` 等 | 以节点 ID 为键的对象 |
| 节点 | 节点数组，含位置、尺寸、颜色、widget 值 | `class_type`、`inputs`、`_meta.title` |
| 连线 | `links` 数组与端口索引 | `inputs` 里的 `[node_id, output_index]` |
| 布局 | 保留，供界面编辑 | 不包含，体积更小 |
| 用途 | 在界面打开继续编辑 | 提交给 `/prompt` 或 API v2 |

一个完整的 API prompt 示例（基于官方文档的 SD1.5 图，所有模型名需替换成你本地存在的文件）：

```json
{
  "3": {
    "class_type": "KSampler",
    "inputs": {
      "seed": 42, "steps": 20, "cfg": 8.0, "sampler_name": "euler",
      "scheduler": "normal", "denoise": 1.0, "model": ["4", 0],
      "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]
    },
    "_meta": {"title": "KSampler"}
  },
  "4": {
    "class_type": "CheckpointLoaderSimple",
    "inputs": {"ckpt_name": "v1-5-pruned-emaonly-fp16.safetensors"},
    "_meta": {"title": "Load Checkpoint"}
  },
  "5": {
    "class_type": "EmptyLatentImage",
    "inputs": {"width": 512, "height": 512, "batch_size": 1},
    "_meta": {"title": "Empty Latent Image"}
  },
  "6": {
    "class_type": "CLIPTextEncode",
    "inputs": {"text": "a red fox in snow, photo", "clip": ["4", 1]},
    "_meta": {"title": "CLIP Text Encode (Positive)"}
  },
  "7": {
    "class_type": "CLIPTextEncode",
    "inputs": {"text": "text, watermark", "clip": ["4", 1]},
    "_meta": {"title": "CLIP Text Encode (Negative)"}
  },
  "8": {
    "class_type": "VAEDecode",
    "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
    "_meta": {"title": "VAE Decode"}
  },
  "9": {
    "class_type": "SaveImage",
    "inputs": {"filename_prefix": "api", "images": ["8", 0]},
    "_meta": {"title": "Save Image"}
  }
}
```

注意 `["4", 0]` 的含义是“节点 4 的第 0 个输出”，`["4", 2]` 是 CheckpointLoaderSimple 的 VAE 输出。节点 ID 是字符串键；改图时不要移动或改名模型文件来“让脚本跑通”。用 `GET /object_info/CheckpointLoaderSimple` 可以查看当前 `ckpt_name` 下拉中有哪些文件。

## 关键端点

以下路径来自 v0.49.0 `server.py` 与官方 Server Routes 文档：

| 方法与路径 | 作用 | 关键请求/响应 |
| --- | --- | --- |
| `POST /prompt` | 校验并入队一个 API prompt | 请求体含 `prompt`，可选 `client_id`、`prompt_id`、`extra_data`；成功返回 `prompt_id`、`number`、`node_errors`；校验失败返回 400 + `error`/`node_errors` |
| `GET /prompt` | 查询当前队列/执行信息 | 返回当前队列状态；与 `POST /prompt` 不同，不能用来提交 |
| `GET /queue` | 查看队列 | 返回 `queue_running`、`queue_pending` |
| `POST /queue` | 管理队列 | 请求体可含 `clear: true` 清空，或 `delete: [prompt_id, ...]` 删除指定等待任务 |
| `GET /history/{prompt_id}` | 查某次任务的输出记录 | 返回以 `prompt_id` 为键的对象；`outputs` 下按节点 ID 列 `images` 等 |
| `GET /history` | 查历史列表 | 可用 `max_items`、`offset` 查询参数 |
| `POST /history` | 清空/删除历史 | 请求体 `clear` 或 `delete` 列表 |
| `GET /view` | 取回文件 | 查询参数 `filename`、`subfolder`、`type`（`output`/`input`/`temp`） |
| `POST /upload/image` | 上传输入图片 | `multipart/form-data`，文件字段 `image`；可选 `type`（默认 `input`）、`subfolder`、`overwrite`；返回 `name`、`subfolder`、`type` |
| `POST /interrupt` | 停止执行 | JSON 可带 `prompt_id` 只中断当前正在运行且匹配的任务；不带参数时全局中断当前任务 |
| `GET /object_info` | 获取所有节点定义 | 返回节点类、输入/输出类型、默认值与下拉候选 |
| `GET /object_info/{node_class}` | 获取单个节点定义 | 例如 `/object_info/CheckpointLoaderSimple` |
| `GET /system_stats` | 查系统信息 | Python 版本、设备、VRAM 等，用于健康检查和基准记录 |
| `WS /ws?clientId=...` | 实时消息与二进制预览 | JSON 进度事件；二进制帧用于预览图或 `SaveImageWebsocket` |
| `POST /free` | 释放内存/模型 | JSON 可含 `unload_models`、`free_memory` |

两个常被忽略的细节：

- `/prompt` 一旦入队，服务器收到的是**提交时的整张图**。你之后在浏览器里改参数、改连线，不会影响已经排队的任务（官方 Server Overview 明确说明）。
- `/interrupt` 不带 `prompt_id` 会中断当前正在运行的任务；带 `prompt_id` 时，v0.49.0 源码只在它匹配当前运行任务时执行中断。批处理中要记录并在必要时使用目标任务 ID。

## 提交、监控、上传与下载：Python 示例

先安装客户端依赖：

```bash
python -m pip install requests websocket-client
```

下面脚本假设 `workflow_api.json` 来自 **Export (API)**，并且你已经在 `http://127.0.0.1:8188` 启动了 ComfyUI。**本机未连接 ComfyUI 服务端，以下脚本未在本机实测，理论预期行为。** 它先建立 WebSocket，再提交任务，等待完成，最后从 `/history` 和 `/view` 下载输出；如果提供 `input_image` 与 `image_node_id`，会先上传图片并把文件名注入 `LoadImage` 节点的 `image` 输入。

```python
from pathlib import Path
from urllib.parse import urlencode
import json
import time
import uuid

import requests
import websocket

BASE = "http://127.0.0.1:8188"
WS_URL = "ws://127.0.0.1:8188/ws"
TIMEOUT = 300


def load_api_prompt(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("nodes"), list):
        raise ValueError("这是 UI workflow JSON；请用 Export (API) 导出 API 格式")
    return data


def upload_image(path):
    with open(path, "rb") as f:
        resp = requests.post(
            f"{BASE}/upload/image",
            files={"image": (Path(path).name, f, "application/octet-stream")},
            data={"type": "input", "overwrite": "true"},
            timeout=60,
        )
    resp.raise_for_status()
    return resp.json()["name"]


def submit_prompt(prompt, client_id):
    resp = requests.post(
        f"{BASE}/prompt",
        json={"prompt": prompt, "client_id": client_id},
        timeout=60,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"/prompt {resp.status_code}: {resp.text}")
    payload = resp.json()
    if payload.get("node_errors"):
        print("node_errors:", json.dumps(payload["node_errors"], ensure_ascii=False))
    return payload["prompt_id"]


def wait_for_completion(ws, prompt_id):
    deadline = time.time() + TIMEOUT
    ws.settimeout(5)
    while time.time() < deadline:
        try:
            raw = ws.recv()
        except websocket.WebSocketTimeoutException:
            continue
        if isinstance(raw, bytes):
            continue  # 预览图/二进制帧；这里只等 JSON 进度
        msg = json.loads(raw)
        kind = msg.get("type")
        data = msg.get("data", {})
        if data.get("prompt_id") != prompt_id:
            continue
        if kind in ("execution_error", "execution_interrupted"):
            raise RuntimeError(f"{kind}: {data}")
        if kind == "execution_success":
            return
        if kind == "executing" and data.get("node") is None:
            return
    raise TimeoutError(f"等待 {prompt_id} 超时")


def fetch_history(prompt_id):
    for _ in range(20):
        resp = requests.get(f"{BASE}/history/{prompt_id}", timeout=30)
        resp.raise_for_status()
        entry = resp.json().get(prompt_id)
        if entry:
            return entry
        time.sleep(0.25)
    raise RuntimeError("history 尚未包含该 prompt_id")


def download_outputs(prompt_id, out_dir):
    entry = fetch_history(prompt_id)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    for node_id, node_output in entry.get("outputs", {}).items():
        for index, image in enumerate(node_output.get("images", [])):
            query = urlencode({
                "filename": image["filename"],
                "subfolder": image.get("subfolder", ""),
                "type": image.get("type", "output"),
            })
            resp = requests.get(f"{BASE}/view?{query}", timeout=120)
            resp.raise_for_status()
            dest = out / f"{node_id}_{index}_{image['filename']}"
            dest.write_bytes(resp.content)
            saved.append(dest)
    return saved


def run_job(api_json, out_dir, input_image=None, image_node_id=None):
    prompt = load_api_prompt(api_json)
    client_id = str(uuid.uuid4())
    ws = websocket.create_connection(f"{WS_URL}?clientId={client_id}", timeout=30)
    try:
        if input_image and image_node_id:
            prompt[image_node_id]["inputs"]["image"] = upload_image(input_image)
        prompt_id = submit_prompt(prompt, client_id)
        wait_for_completion(ws, prompt_id)
    finally:
        ws.close()
    return download_outputs(prompt_id, out_dir)


if __name__ == "__main__":
    # 无输入图：python server_client.py
    # 有 LoadImage 节点 10：run_job("workflow_api.json", "outputs", "input.png", "10")
    print(run_job("workflow_api.json", "outputs"))
```

如果只想 HTTP 轮询、不想维护 WebSocket，可以用同一套流程：`POST /prompt` 拿 `prompt_id`，循环 `GET /history/{prompt_id}`，为空时用 `GET /queue` 看是否还在排队/运行，完成后调用 `/view` 下载。轮询间隔要加退避与总超时；`history` 不包含尚未完成的任务，不要把“history 为空”直接当成失败。

验证步骤（未在本机实测，理论预期行为）：

1. 用 `python main.py --disable-auto-launch` 启动本机 server，确认 `curl http://127.0.0.1:8188/system_stats` 能返回 JSON。
2. 在界面把一条已验证的工作流 **Export (API)** 为 `workflow_api.json`，确认 `ckpt_name` 等模型名与本地文件一致。
3. 保存脚本为 `server_client.py`，安装 `requests` 与 `websocket-client`，运行 `python server_client.py`；预期在 `outputs/` 看到下载文件且终端无 traceback。
4. 测试上传时，使用带 `LoadImage` 的 workflow，把节点 ID 与图片路径传给 `run_job`；预期响应中的 `name` 被注入 `inputs.image`，而不是硬编码原文件名。

API prompt 中的输入图片节点通常是 `LoadImage`，其输入名是 `image`，值为 `/upload/image` 返回的 `name`（官方 `nodes.py` 中 `LoadImage.INPUT_TYPES` 定义）。上传返回的 `name` 可能因重名被服务器改成 `file (1).png`，所以必须使用返回值，而不是假设文件名不变。

## WebSocket 进度事件

连接 `ws://127.0.0.1:8188/ws?clientId=<id>` 后，服务器发送 JSON 消息；官方 Server Messages 文档列出的内置类型如下：

| 事件 `type` | 何时发送 | 关键数据 |
| --- | --- | --- |
| `status` | 队列状态变化 | `exec_info.queue_remaining` |
| `execution_start` | 一个 prompt 即将开始执行 | `prompt_id` |
| `execution_cached` | 执行开始时，部分节点结果命中缓存 | `prompt_id`、被跳过的 `nodes` 列表 |
| `executing` | 新节点即将执行；`node` 为 `None` 表示执行结束 | `node`、`prompt_id` |
| `progress` | 支持进度的节点运行中 | `node`、`prompt_id`、`value`、`max` |
| `executed` | 节点返回 UI 更新时（不是每个节点完成都发） | `node`、`prompt_id`、`output` |
| `execution_success` | 所有节点成功执行完 | `prompt_id`、`timestamp` |
| `execution_error` | 执行中抛错 | `prompt_id` 及错误信息 |
| `execution_interrupted` | 任务被中断 | `prompt_id`、`node_id`、`node_type`、`executed` |

注意事项：

- 判断完成时同时处理 `execution_success` 与 `executing` 的 `node is None`；只等 `executed` 会漏掉不返回 UI 更新的节点。
- `execution_error` 是执行期错误；`/prompt` 返回 400 是校验期错误。两者要分别处理。
- 二进制帧可能是采样预览或 `SaveImageWebsocket` 节点输出的图像；官方 API 示例说明这类帧前 8 字节是类型/元数据，后面才是图像数据。不要对 bytes 直接 `json.loads`。
- `SaveImageWebsocket` 是内置节点（`class_type: "SaveImageWebsocket"`），适合不想把图片落盘的实时应用；普通批处理仍优先 `SaveImage` + `/history` + `/view`，便于重试与审计。

## 参数注入与 API JSON 转换思路

不要直接修改 UI workflow JSON 后提交。正确流程是：

1. 在 ComfyUI 中验证一条工作流，菜单选择 **Export (API)**，保存 `workflow_api.json`。
2. 用 `GET /object_info/{class_type}` 查节点输入名、类型与下拉候选；例如 `CheckpointLoaderSimple` 的候选模型从 `/object_info/CheckpointLoaderSimple` 或 `/models/checkpoints` 查。
3. 在脚本中读取 API JSON，**按节点 ID 和输入名**改值：

```python
prompt["3"]["inputs"]["seed"] = 12345
prompt["3"]["inputs"]["cfg"] = 6.5
prompt["6"]["inputs"]["text"] = "a red fox in snow, photo"
```

4. 不要随手改 `class_type`、节点 ID 或 `[node_id, output_index]` 链接；只改变量值，除非你确实要改图结构。子图导出后的节点 ID 可能是带层级的形式，必须检查导出 JSON，不能假设默认文生图里的 `"3"`、`"6"` 永远成立。
5. 提交失败时读取响应里的 `error` 与 `node_errors`，按节点 ID 和字段名修正；不要重试同一张错误 JSON。Ch 25 会在此之上加参数矩阵、重试、输出命名与账本。

## 安全：只绑定本机、`--listen` 风险与反向代理

ComfyUI 默认监听 `127.0.0.1:8188`，本地 raw Server API **默认没有面向公网的用户认证**。启动参数文档与源码给出的边界：

- 默认 `--listen` 为 `127.0.0.1`；只在本机使用，不要加 `--listen`。
- `--listen` 不带 IP 时默认绑定 `0.0.0.0,::`，即所有 IPv4/IPv6 接口；`--listen 0.0.0.0` 同样对所有网卡开放。
- `--enable-cors-header` 会放开跨域访问；不需要时不要开。
- `--tls-keyfile` / `--tls-certfile` 只负责 HTTPS 传输，不提供登录认证；不要把“有 TLS”当成“安全”。
- `/upload/image` 可以往 input 目录写文件，`/view` 可以读取 input/output/temp 下文件，`/prompt` 可以占用 GPU 和磁盘；即使接口有路径检查，也不等于可以对不可信网络开放。
- 远程访问的正确结构是：ComfyUI 仍绑定 `127.0.0.1` 或内网地址，前面放带认证、TLS、访问日志和限流的反向代理/VPN，并限制来源 IP；不要把 `0.0.0.0:8188` 直接映射到公网。
- 不要把 ComfyUI 账号 API key、代理密码或私有提示词写进 URL、截图、workflow JSON 或日志；提交 bug report 前先脱敏。

ComfyUI 的 `--offline` 管前端外部资源与 Partner Nodes，不替代网络隔离；`--listen` 的网络暴露要单独治理。

## 失败案例

- **把 UI workflow JSON 当 API prompt 提交**：顶层是 `nodes`/`links` 数组，`/prompt` 期待以节点 ID 为键的 API 图。脚本里的 `load_api_prompt` 会直接拦截；修正方式是回到界面重新 **Export (API)**，而不是手写转换器。
- **弄丢 `prompt_id`**：`POST /prompt` 会返回 `prompt_id`；如果客户端另造一个 UUID 去过滤 WebSocket，却不与服务器返回值/请求值一致，就会收不到匹配事件。始终保存响应里的 `prompt_id`，并只处理该 ID 的消息。
- **未处理队列阻塞**：`/prompt` 返回成功只代表入队，不代表开始执行。默认并发为 1 时，后续任务会等待；批量脚本若不限制在途数量、不设超时，就会堆满队列。应限制 in-flight、轮询 `/queue`、对 429/超时退避，必要时用 `/interrupt` 清理当前任务。
- **WebSocket 断开后仍死等**：应设置超时，并在连接异常时回退到 `/history` + `/queue` 轮询；不要无限阻塞。
- **把 `executing` 误当成每个节点完成事件**：`executing` 表示“即将执行该节点”，真正的错误在 `execution_error`，全部完成看 `execution_success` 或 `executing` 的 `node is None`。
- **把 `--listen` 当成方便选项**：暴露后别人可以提交任务、上传文件、读取输出并消耗你的 GPU；远程访问必须加认证代理与网络隔离。

## 底层机制：它是怎么运行的？

ComfyUI Server 基于 `aiohttp` 与 `asyncio`。`PromptServer` 注册 HTTP 路由，执行队列由 `PromptExecutor` 管理：

```
POST /prompt
  ├─ 读取 JSON；检查 prompt 字段与 prompt_id 合法性
  ├─ validate_prompt：节点类、输入名/类型、下拉值 → 失败返回 400 + node_errors
  ├─ 入队 (number, prompt_id, prompt, extra_data, ...)
  └─ 返回 prompt_id + number
        │
        ▼
PromptExecutor 依次取任务 → 执行节点 → 命中缓存则跳过
        ├─ send_sync 广播/发送 WebSocket 事件（start/cached/executing/progress/success/error）
        └─ 完成后把 outputs 元数据写入 history，文件留在 output/ 或 temp/
        │
GET /history/{prompt_id} → 读元数据（filename/subfolder/type）
GET /view?...            → 按目录类型读文件字节
```

前端页面也走同一组接口：`api.fetchApi()` 发 HTTP 请求，`/ws` 监听 `send_sync` 事件。因此“网页能跑”与“脚本能跑”共享同一套校验与队列，只是前端把 UI workflow 转成了 API prompt。理解这个链路后，排查 API 问题时就不会把 UI 保存失败、prompt 校验失败、执行异常和文件下载失败混成一类。

## 对比与取舍

| 方案 | 优点 | 代价 | 适用场景 |
| --- | --- | --- | --- |
| UI workflow JSON | 保留布局、组、颜色，适合编辑 | 不能直接提交 `/prompt` | 设计、修改、交付给人 |
| API prompt JSON | 结构干净、体积小、可脚本改参数 | 不含布局；节点 ID 需核对 | 提交、批处理、自动化 |
| HTTP 轮询 `/history` | 实现简单，不依赖 WebSocket | 延迟高、需要退避，无法看实时进度 | 简单批任务、WS 断线回退 |
| WebSocket + `/history` | 实时进度、缓存/错误信息完整，官方推荐 | 需要处理连接、超时、多客户端过滤 | 交互应用、批处理监控 |
| raw Server API | 本机完整队列/节点/文件表面 | 无跨版本兼容保证 | 自托管工具、学习机制 |
| Comfy API v2 + SDK | 版本化、跨 Cloud/自托管代理 | 自托管需要 API Proxy；概念层不同 | 新应用、生产集成 |

## 踩雷集锦

- **错误直觉 → 正确认识**：把 `workflow.json` 改名成 `api.json` 就能提交。**正确认识**：格式由结构决定，不是扩展名；必须从菜单 **Export (API)** 导出。
- **错误直觉 → 正确认识**：`/prompt` 返回 200 就表示图片生成完了。**正确认识**：200 只表示已入队；完成要等 WS 事件或 history 出现。
- **错误直觉 → 正确认识**：`/history` 里没有就是失败。**正确认识**：排队/运行中的任务还没有 history；应查 `/queue` 并等待。
- **错误直觉 → 正确认识**：`executed` 会在每个节点完成时触发。**正确认识**：它只在节点返回 UI 更新时发送；完成判断用 `execution_success` 或 `executing` 的 `node is None`。
- **错误直觉 → 正确认识**：默认加 `--listen` 只是为了远程打开页面。**正确认识**：它会把任务提交、文件上传/读取和 GPU 占用一起暴露；本地 raw API 默认没有公网认证。
- **错误直觉 → 正确认识**：WebSocket 收到 bytes 可以直接解析成 JSON。**正确认识**：二进制帧是预览/图像数据，JSON 事件在文本帧里。

## 进阶：再往深一层

- **用 `/object_info` 做输入校验**：提交前读取目标节点的定义，检查必填输入、枚举值和类型；模型名从 `/models/{folder}` 或节点定义里的下拉列表获取，避免盲猜。
- **健康检查与基准**：`GET /system_stats` 可查 Python/设备/VRAM 信息；在 Ch 22 的基准记录中把它和 `/queue`、耗时一起保存。
- **队列管理**：`POST /queue` 可清空或删除等待任务，`POST /free` 可请求卸载模型/释放内存；在共享实例上要谨慎，这些操作会影响其他任务。
- **实时图像流**：`SaveImageWebsocket` 把图像直接经 WS 发回，不落盘；为了重试、审计和失败恢复，批量生产仍更适合 `SaveImage` + history + `/view`。
- **自定义路由**：自定义节点可在 `PromptServer.instance.routes` 上注册新路由，把运行中的控制消息送进执行器；这属于 Ch 26 的扩展开发范围。
- **v2 API Proxy**：如果应用需要跨版本兼容，用官方 Comfy SDK 与 API v2；自托管时可加 `comfy-api-proxy`，把本机 raw API 适配到 v2，而不是让业务代码绑定 raw 端点的细节。

## 动手练习

1. 启动本机服务：`python main.py --disable-auto-launch`，用 `curl http://127.0.0.1:8188/system_stats` 和 `/object_info/CheckpointLoaderSimple` 检查响应。验收：能读出可用模型名与设备信息。
2. 从界面导出一份 API JSON，检查顶层是节点 ID 字典而不是 `nodes` 数组；修改一个 seed，提交到 `/prompt` 并保存返回的 `prompt_id`。验收：能解释 `node_errors` 为空代表什么。
3. 用 `POST /upload/image` 上传一张图，把返回的 `name` 注入 `LoadImage` 节点，提交并确认输出。验收：不使用硬编码文件名，能处理重名后缀。
4. 用本章脚本连接 `/ws` 监控一次任务，再断开连接，改用 `/history` 和 `/queue` 轮询完成同一任务。验收：能说出两种方式各自能观察到什么。
5. 故意把 UI workflow JSON 放进 `workflow_api.json` 运行脚本，记录被拦截的原因；再修正为 API JSON。验收：能列出两者至少三个结构差异。
6. 检查自己的启动参数，确认服务只绑定 `127.0.0.1`；写一份“如果远程访问需要什么代理与认证”的清单。验收：不把 `--listen` 当默认配置。

## 本章重点整理

- ComfyUI 默认是本地 HTTP + WebSocket 服务，地址 `http://127.0.0.1:8188`；`--disable-auto-launch` 可无浏览器启动。
- `/prompt` 接收 API prompt 格式，返回 `prompt_id`；UI workflow JSON 含布局和组，必须经 **Export (API)** 转换。
- 关键端点：`/prompt` 提交、`/queue` 查队列、`/history` 查输出、`/view` 取文件、`/upload/image` 上传、`/interrupt` 中断、`/object_info` 查节点、`/ws` 收实时事件。
- 队列与历史不同：入队不等于完成；`/history` 只记录已完成任务的输出元数据。
- WebSocket 事件里，`executing` 的 `node is None` 或 `execution_success` 可表示完成；`execution_error` 与 `/prompt` 的 400 校验错误要分开处理。
- 参数注入用节点 ID + 输入名改 API JSON；核对 `/object_info`，不要改错连接或假设默认节点 ID。
- 默认只绑定本机且无认证；远程必须使用带认证/TLS/限流的反向代理或 VPN，不要暴露公网。
- raw Server API 无跨版本兼容保证；需要跨部署兼容时用官方 SDK / API v2。

## 自我检核

- [ ] 不看笔记，能画出 `/prompt → 队列 → 执行 → /ws → /history → /view` 的完整链路吗？
- [ ] 为什么 UI workflow JSON 不能直接提交？如果只有 UI JSON，怎么得到 API prompt？
- [ ] `prompt_id` 和 `client_id` 各自负责什么？丢失 `prompt_id` 会导致什么问题？
- [ ] 用 `/upload/image` 上传后，为什么不能假定返回的 `name` 等于原文件名？
- [ ] `/prompt` 返回 400 与 WebSocket `execution_error` 分别对应哪个阶段？各应怎么修？
- [ ] 如何判断一次任务已完成？为什么只看 `executed` 不可靠？
- [ ] 默认只绑定本机时，远程访问需要哪些额外层？`--listen` 和 `--enable-cors-header` 各自放大了什么风险？
- [ ] 什么时候选 HTTP 轮询，什么时候选 WebSocket + history？各有什么边界？

## 延伸阅读

- **[ComfyUI Server Overview: REST and WebSocket APIs](https://docs.comfy.org/development/comfyui-server/comms_overview)**
  - 读“Starting the Server / How the Server Works”；建立本地 HTTP/WS 服务的整体模型。前提：已能启动 ComfyUI。
- **[ComfyUI Server Routes (HTTP and WebSocket API)](https://docs.comfy.org/development/comfyui-server/comms_routes)**
  - 读“Built in routes / WebSocket Communication”；查每个路径的职责。前提：知道 HTTP 方法与 JSON 的基本概念。
- **[ComfyUI Server Messages (WebSocket API)](https://docs.comfy.org/development/comfyui-server/comms_messages)**
  - 读“Built in message types / Using executed”；核对事件字段与 `executed` 的真实语义。前提：已读过 Server Routes。
- **[ComfyUI Server API Examples](https://docs.comfy.org/development/comfyui-server/api-examples)**
  - 读三种方法：Submit and Forget、WebSocket + History、SaveImageWebsocket；对照你的客户端实现。前提：已导出 API JSON。
- **[ComfyUI Workflow API Format](https://docs.comfy.org/development/api-development/workflow-api-format)**
  - 读“Save Format vs API Format / How to Export”；掌握 UI 与 API JSON 的转换边界。前提：能打开前端工作流菜单。

→ [Ch 25 批处理生产流水线：参数注入、重试、命名与账本](./25-batch-production-pipeline.md)
