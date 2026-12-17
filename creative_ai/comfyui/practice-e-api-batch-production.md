# 练习 E：API 批处理 10 个变体并生成清单

> **目标**：用一份 API prompt 模板和 10 条变体参数，写一个可重复运行的批处理脚本：精确注入参数、批量提交（或 mock 模拟）、收集输出、失败重试、去重续跑，并生成 `run-manifest.jsonl` 与汇总表。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15 发布）与 docs.comfy.org 的 Server API 文档（2026-12-17）为基线。编写环境没有 ComfyUI 运行时；参考脚本的 **mock 模式** 已在本机用 Python 3 实际运行并贴出真实输出，**server 模式** 未在本机实测，理论预期行为，文末给出验证命令。

## 任务目标

给定一个文生图 API prompt 模板（7 个节点：CheckpointLoaderSimple、CLIPTextEncode、EmptyLatentImage、KSampler、VAEDecode、SaveImage），以及 10 条变体参数（不同提示词、seed、尺寸、步数、CFG），完成：

1. 读取变体清单（JSONL），校验字段与取值。
2. 把每条变体注入模板：使用整值占位符 + 定点写入，禁止全局字符串替换。
3. 生成稳定的 `job_id`，对已成功任务去重，支持断点续跑。
4. 提交到 ComfyUI（或 mock 模式模拟），轮询直到完成，设置超时与重试。
5. 按命名规范收集输出文件，写出 `run-manifest.jsonl` 与 `run-summary.json`。
6. 汇总成功/失败/重试/输出数量，打印一张可读汇总。

## 前置知识

- [Ch 24 Server API 与 API JSON](./24-server-api-and-api-json.md)：知道 API prompt JSON 与 UI 工作流 JSON 的区别，以及 `/prompt`、`/history`、`/view` 的用途。
- [Ch 25 批处理生产流水线](./25-batch-production-pipeline.md)：占位符渲染、`job_id` 去重、重试分类与账本字段。
- 基础 Python：读写文件、JSON、HTTP 请求、命令行参数。不需要 GPU 或 ComfyUI 安装即可完成 mock 部分。

## 交付清单

完成后你的目录应包含：

```
practice-e/
├── variants.jsonl          # 10 条输入变体（本练习已给出）
├── practice_e.py           # 你的批处理脚本（参考解答提供完整版本）
├── run-manifest.jsonl      # 10 条记录的账本（成功或失败都要有记录）
├── run-summary.json        # 汇总统计与逐行状态
└── outputs/                # 输出文件（mock 模式生成 .png.txt 占位说明）
```

验收会检查：

- `variants.jsonl` 有 10 条且 `id` 唯一。
- `run-manifest.jsonl` 至少有 10 条对应记录，字段完整，`status` 与 `attempts` 合理。
- 第二次运行同一清单时，10 条全部跳过，不产生新任务。
- 模拟失败的任务被重试并在账本里留下真实 `attempts`。
- 非法输入（尺寸不是 8 的倍数、缺少占位符参数）在提交前报错退出。
- 脚本不依赖第三方 Python 包（标准库即可）。

## 精确规格

### 输入模板

模板使用节点 ID 作为顶层键，可变量写成整值占位符 `{{name}}`：

| 节点 ID | class_type | 可变量 |
|---|---|---|
| `4` | CheckpointLoaderSimple | `ckpt_name = {{model}}` |
| `5` | EmptyLatentImage | `width = {{width}}`、`height = {{height}}`、`batch_size = 1` |
| `6` | CLIPTextEncode | `text = {{prompt}}` |
| `7` | CLIPTextEncode | `text = {{negative}}` |
| `3` | KSampler | `seed = {{seed}}`、`steps = {{steps}}`、`cfg = {{cfg}}` |
| `8` | VAEDecode | 固定连线 |
| `9` | SaveImage | `filename_prefix = {{filename_prefix}}` |

默认值：`model=sd15-base.safetensors`、`width=512`、`height=512`、`steps=20`、`cfg=7.0`、`negative="text, watermark"`、`filename_prefix="batch-e"`。每条任务的前缀会拼成 `batch-e/<id>_<seed>`。

### 10 条变体

`variants.jsonl` 的完整内容如下（已随本练习给出）：

```jsonl
{"id": "v01", "prompt": "a red lighthouse on a rocky coast, dawn", "negative": "text, watermark", "seed": 101, "width": 512, "height": 512, "steps": 20, "cfg": 7.0}
{"id": "v02", "prompt": "a red lighthouse on a rocky coast, noon", "negative": "text, watermark", "seed": 102, "width": 512, "height": 512, "steps": 20, "cfg": 7.0}
{"id": "v03", "prompt": "a red lighthouse on a rocky coast, dusk", "negative": "text, watermark", "seed": 103, "width": 512, "height": 512, "steps": 20, "cfg": 7.0}
{"id": "v04", "prompt": "a red lighthouse on a rocky coast, storm", "negative": "text, watermark", "seed": 104, "width": 640, "height": 448, "steps": 20, "cfg": 7.0}
{"id": "v05", "prompt": "a red lighthouse on a rocky coast, snow", "negative": "text, watermark", "seed": 105, "width": 640, "height": 448, "steps": 20, "cfg": 7.0}
{"id": "v06", "prompt": "a red lighthouse on a rocky coast, fog", "negative": "text, watermark", "seed": 106, "width": 512, "height": 768, "steps": 24, "cfg": 7.0}
{"id": "v07", "prompt": "a red lighthouse on a rocky coast, sunset", "negative": "text, watermark", "seed": 107, "width": 512, "height": 768, "steps": 24, "cfg": 7.0}
{"id": "v08", "prompt": "a red lighthouse on a rocky coast, blue hour", "negative": "text, watermark", "seed": 108, "width": 512, "height": 512, "steps": 28, "cfg": 6.5}
{"id": "v09", "prompt": "a red lighthouse on a rocky coast, golden hour", "negative": "text, watermark", "seed": 109, "width": 512, "height": 512, "steps": 28, "cfg": 6.5}
{"id": "v10", "prompt": "a red lighthouse on a rocky coast, moonlit", "negative": "text, watermark", "seed": 110, "width": 512, "height": 512, "steps": 28, "cfg": 6.5}
```

### 账本字段

`run-manifest.jsonl` 每行一个 JSON 对象，必须包含：

| 字段 | 说明 |
|---|---|
| `job_id` | 解析后 prompt 的规范化 SHA256 前 16 位 |
| `input_id` | 变体 `id`（`v01`…`v10`） |
| `prompt_id` | ComfyUI 返回的 `prompt_id`；mock 模式为 `mock-<job_id>` |
| `seed` | 实际种子 |
| `model` | checkpoint 文件名 |
| `prompt` | 正向提示词 |
| `params` | `width`、`height`、`steps`、`cfg` |
| `output_files` | 输出文件路径列表 |
| `status` | `succeeded` 或 `failed` |
| `attempts` | 尝试次数 |
| `started_at` / `finished_at` | ISO 8601 UTC 时间戳 |
| `duration_s` | 本条墙钟耗时（秒） |
| `error` | 失败原因或 `null` |
| `mode` | `mock` 或 `server` |

### 命令行接口

```bash
python3 practice_e.py --mode mock \
  --input variants.jsonl \
  --manifest run-manifest.jsonl \
  --summary run-summary.json \
  --output-dir outputs

python3 practice_e.py --mode server --server http://127.0.0.1:8188 \
  --input variants.jsonl --manifest run-manifest.jsonl \
  --summary run-summary.json --output-dir outputs \
  --timeout 600 --poll 2 --retries 2
```

mock 模式专用于无 GPU/无 server 的环境：`--fail-once v07`（默认开启）让 `v07` 第一次尝试抛临时超时，第二次成功；`--permanent-fail v10` 可让指定任务永久失败以验证失败路径。

## 验收标准

| 编号 | 标准 | 判定方式 |
|---|---|---|
| A1 | 10 条记录完整 | 首次 mock 运行后 `run-manifest.jsonl` 有 10 个 `input_id`，`v01`…`v10` 无缺漏 |
| A2 | 可重跑 | 再次运行相同命令，全部返回 `action: skip`，账本行数不增加 |
| A3 | 幂等/去重 | 相同 prompt 的 `job_id` 相同；修改任一参数得到不同 `job_id` |
| A4 | 失败重试 | `v07` 的账本记录 `attempts: 2` 且 `status: succeeded`；永久失败任务不无限重试 |
| A5 | 命名规范 | `filename_prefix` 为 `batch-e/<id>_<seed>`；输出路径含 `input_id` 与 seed |
| A6 | 非法输入拦截 | 尺寸非 8 的倍数、缺失占位符参数、重复 `id` 均在提交前报错（非零退出） |
| A7 | 汇总表 | `run-summary.json` 给出 `total_records`、`succeeded`、`failed`、`total_attempts`、`retried_records`、`output_files` |
| A8 | server 模式路径 | 代码存在提交、轮询、超时、下载输出逻辑，并在文档标注未实测 |

## 输入/验收测试（含边界与非法输入）

参考解答已在本机通过以下测试。临时文件路径按需替换，错误与统计信息为实际运行输出。

**非法尺寸**：`width=513` 会被 8 的倍数校验拦下：

```
$ python3 practice_e.py --mode mock --input /tmp/bad.jsonl --manifest /tmp/bad-manifest.jsonl --summary /tmp/bad-summary.json --output-dir /tmp/bad-out
error: bad: width/height must be multiples of 8
exit=2
```

**模板缺参数**：模板里写了 `{{brand_style}}`，但输入清单和默认值都没有该字段：

```
$ python3 practice_e.py --mode mock --input one-row.jsonl --template /tmp/tpl-missing.json --manifest /tmp/bad-manifest.jsonl --summary /tmp/bad-summary.json --output-dir /tmp/bad-out
error: missing parameter 'brand_style' at prompt.6.inputs.text
exit=2
```

**永久失败**：打开 `--permanent-fail v10` 时，`v10` 只尝试一次就记为失败，进程返回非零退出码（节选最后两行）：

```
$ python3 practice_e.py --mode mock --permanent-fail v10 --fail-once "" --input variants.jsonl --manifest /tmp/perm-manifest.jsonl --summary /tmp/perm-summary.json --output-dir /tmp/perm-out --backoff 0
{"input_id": "v10", "job_id": "ba359e145d6f46c7", "action": "failed", "attempts": 1, "error": "simulated permanent validation error"}
{"total_records": 10, "succeeded": 9, "failed": 1, "total_attempts": 10, "retried_records": [], "output_files": 9}
exit=1
```

**边界**：`id` 重复会在读取清单时报错；空文件报 “no variants found”；JSON 行解析失败会带行号。自行补充这三类测试并记录输出。

## 分段实现建议

1. **先写参数层**：`load_variants`、`build_prompt`、`render_template`。用断言确保 `prompt["3"]["inputs"]["seed"] == params["seed"]` 与 `width` 一致。此时不碰网络。
2. **再写账本层**：`read_manifest`、`append_manifest`、`job_id_for`、`write_summary`。用两条相同参数验证同批去重与重跑跳过。
3. **写 runner 接口**：`run_mock` 与 `run_server` 返回 `(prompt_id, output_files)`；把“临时错误”与“永久错误”分成两个异常类。
4. **接重试与超时**：`process_row` 对临时错误退避重试，对永久错误直接记账失败；成功后立刻追加账本并更新内存去重表。
5. **补汇总与 CLI**：打印逐条结果与汇总 JSON；最后用本机 mock 跑两遍，再按文末命令在真实 server 上验证。

## 完整参考解答

<details>
<summary>完整参考解答</summary>

### `practice_e.py`

以下脚本只使用 Python 标准库。mock 模式与本机测试输出为真实运行结果；`--mode server` 分支未在本机实测。

```python
#!/usr/bin/env python3
"""Practice E: batch-submit 10 image variants and write a manifest.

Modes:
  mock    -- no ComfyUI server needed; validates injection, retry, manifest, dedup.
  server  -- talks to a running ComfyUI server (untested in the course host).

Only the Python standard library is used.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

TEMPLATE = {
    "3": {"class_type": "KSampler", "inputs": {
        "seed": "{{seed}}", "steps": "{{steps}}", "cfg": "{{cfg}}",
        "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0,
        "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0],
        "latent_image": ["5", 0]}},
    "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "{{model}}"}},
    "5": {"class_type": "EmptyLatentImage", "inputs": {"width": "{{width}}", "height": "{{height}}", "batch_size": 1}},
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt}}", "clip": ["4", 1]}},
    "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{negative}}", "clip": ["4", 1]}},
    "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
    "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "{{filename_prefix}}", "images": ["8", 0]}},
}

DEFAULTS = {
    "prompt": "a red lighthouse on a rocky coast",
    "negative": "text, watermark",
    "seed": 0,
    "model": "sd15-base.safetensors",
    "width": 512,
    "height": 512,
    "steps": 20,
    "cfg": 7.0,
    "filename_prefix": "batch-e",
}
INT_FIELDS = {"seed", "width", "height", "steps"}
PLACEHOLDER = re.compile(r"^\{\{(\w+)\}\}$")
LEFTOVER = re.compile(r"\{\{\w+\}\}")

class PipelineError(Exception):
    """Permanent error: retrying the same job will not fix it."""

class TransientError(Exception):
    """Temporary error: retrying the same job may succeed."""

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def render_template(value, params: dict, path: str = "prompt"):
    if isinstance(value, dict):
        return {k: render_template(v, params, f"{path}.{k}") for k, v in value.items()}
    if isinstance(value, list):
        return [render_template(v, params, f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, str):
        match = PLACEHOLDER.match(value)
        if match:
            key = match.group(1)
            if key not in params:
                raise PipelineError(f"missing parameter {key!r} at {path}")
            return params[key]
        if LEFTOVER.search(value):
            raise PipelineError(f"placeholder must be a whole value, not embedded: {path}")
    return value

def load_variants(path: Path) -> list[dict]:
    rows, seen = [], set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PipelineError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        if "id" not in row or "prompt" not in row:
            raise PipelineError(f"{path}:{lineno}: id and prompt are required")
        if row["id"] in seen:
            raise PipelineError(f"{path}:{lineno}: duplicate input id {row['id']!r}")
        seen.add(row["id"])
        rows.append(row)
    if not rows:
        raise PipelineError(f"{path}: no variants found")
    return rows

def build_prompt(row: dict, template: dict) -> tuple[dict, dict]:
    params = copy.deepcopy(DEFAULTS)
    for key in DEFAULTS:
        if key in row and row[key] not in (None, ""):
            params[key] = row[key]
    for key in INT_FIELDS:
        params[key] = int(params[key])
    params["cfg"] = float(params["cfg"])
    params["filename_prefix"] = f"{params['filename_prefix']}/{row['id']}_{params['seed']}"
    if params["width"] % 8 or params["height"] % 8:
        raise PipelineError(f"{row['id']}: width/height must be multiples of 8")
    prompt = render_template(copy.deepcopy(template), params)
    # Guard rails: fail fast on the two inputs most likely to be mis-injected.
    if prompt["3"]["inputs"]["seed"] != params["seed"]:
        raise PipelineError(f"{row['id']}: seed injection mismatch")
    if prompt["5"]["inputs"]["width"] != params["width"]:
        raise PipelineError(f"{row['id']}: width injection mismatch")
    return prompt, params

def job_id_for(prompt: dict) -> str:
    return hashlib.sha256(canonical(prompt).encode("utf-8")).hexdigest()[:16]

def read_manifest(path: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    if not path.exists():
        return latest
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            latest[entry["job_id"]] = entry
    return latest

def append_manifest(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(canonical(entry) + "\n")

def http_json(url: str, payload: dict | None = None, timeout: float = 30.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

def submit_server(prompt: dict, server: str, client_id: str) -> str:
    payload = {"prompt": prompt, "client_id": client_id}
    try:
        result = http_json(f"{server}/prompt", payload)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise PipelineError(f"POST /prompt rejected ({exc.code}): {body[:300]}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise TransientError(f"POST /prompt failed: {exc}") from exc
    if "prompt_id" not in result:
        raise TransientError(f"POST /prompt returned no prompt_id: {result}")
    return result["prompt_id"]

def wait_history(prompt_id: str, server: str, timeout: float, poll: float) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            history = http_json(f"{server}/history/{urllib.parse.quote(prompt_id)}")
        except (urllib.error.URLError, TimeoutError) as exc:
            raise TransientError(f"GET /history failed: {exc}") from exc
        if prompt_id in history:
            return history[prompt_id]
        time.sleep(poll)
    raise TransientError(f"timeout after {timeout}s waiting for {prompt_id}")

def download_outputs(entry: dict, server: str, out_dir: Path) -> list[str]:
    status = entry.get("status") or {}
    if not status.get("completed") or status.get("status_str") != "success":
        raise PipelineError(f"workflow failed: {status}")
    saved = []
    for node_output in entry.get("outputs", {}).values():
        for image in node_output.get("images", []):
            query = urllib.parse.urlencode({
                "filename": image["filename"],
                "subfolder": image.get("subfolder", ""),
                "type": image.get("type", "output"),
            })
            target = out_dir / image.get("subfolder", "") / image["filename"]
            target.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(f"{server}/view?{query}", timeout=60) as resp:
                target.write_bytes(resp.read())
            saved.append(str(target))
    if not saved:
        raise PipelineError("history has no output images")
    return saved

def run_server(row: dict, prompt: dict, args, client_id: str, attempt: int) -> tuple[str, list[str]]:
    prompt_id = submit_server(prompt, args.server, client_id)
    history = wait_history(prompt_id, args.server, args.timeout, args.poll)
    outputs = download_outputs(history, args.server, Path(args.output_dir))
    return prompt_id, outputs

def run_mock(row: dict, prompt: dict, args, client_id: str, attempt: int) -> tuple[str, list[str]]:
    if row["id"] in set(args.fail_once.split(",")) and attempt == 1:
        raise TransientError("simulated transient timeout on first attempt")
    if row["id"] in set(args.permanent_fail.split(",")):
        raise PipelineError("simulated permanent validation error")
    out_dir = Path(args.output_dir) / "mock"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{row['id']}_{prompt['3']['inputs']['seed']}.png.txt"
    target.write_text(json.dumps({"mock": True, "prompt": prompt}, ensure_ascii=False, indent=2), encoding="utf-8")
    return f"mock-{job_id_for(prompt)}", [str(target)]

def process_row(row, template, args, manifest_path, latest, client_id) -> dict:
    prompt, params = build_prompt(row, template)
    jid = job_id_for(prompt)
    previous = latest.get(jid)
    if previous and previous.get("status") == "succeeded":
        return {"input_id": row["id"], "job_id": jid, "action": "skip", "attempts": 0}
    started = now_iso()
    t0 = time.monotonic()
    last_error = None
    for attempt in range(1, args.retries + 2):
        try:
            runner = run_mock if args.mode == "mock" else run_server
            prompt_id, outputs = runner(row, prompt, args, client_id, attempt)
            entry = {
                "job_id": jid, "input_id": row["id"], "prompt_id": prompt_id,
                "seed": params["seed"], "model": params["model"], "prompt": params["prompt"],
                "params": {k: params[k] for k in ("width", "height", "steps", "cfg")},
                "output_files": outputs, "status": "succeeded", "attempts": attempt,
                "started_at": started, "finished_at": now_iso(),
                "duration_s": round(time.monotonic() - t0, 4), "error": None,
                "mode": args.mode,
            }
            append_manifest(manifest_path, entry)
            latest[jid] = entry
            return {"input_id": row["id"], "job_id": jid, "action": "submitted", "attempts": attempt}
        except TransientError as exc:
            last_error = str(exc)
            time.sleep(args.backoff * attempt)
        except PipelineError as exc:
            last_error = str(exc)
            break
    entry = {
        "job_id": jid, "input_id": row["id"], "prompt_id": None, "seed": params["seed"],
        "model": params["model"], "prompt": params["prompt"],
        "params": {k: params[k] for k in ("width", "height", "steps", "cfg")},
        "output_files": [], "status": "failed", "attempts": attempt,
        "started_at": started, "finished_at": now_iso(),
        "duration_s": round(time.monotonic() - t0, 4), "error": last_error,
        "mode": args.mode,
    }
    append_manifest(manifest_path, entry)
    latest[jid] = entry
    return {"input_id": row["id"], "job_id": jid, "action": "failed", "attempts": attempt, "error": last_error}

def write_summary(manifest_path: Path, out_path: Path) -> dict:
    records = list(read_manifest(manifest_path).values())
    succeeded = [r for r in records if r["status"] == "succeeded"]
    failed = [r for r in records if r["status"] != "succeeded"]
    summary = {
        "total_records": len(records),
        "succeeded": len(succeeded),
        "failed": len(failed),
        "total_attempts": sum(r["attempts"] for r in records),
        "retried_records": [r["input_id"] for r in records if r["attempts"] > 1],
        "output_files": sum(len(r["output_files"]) for r in succeeded),
        "total_duration_s": round(sum(r["duration_s"] for r in records), 4),
        "rows": [{"input_id": r["input_id"], "job_id": r["job_id"], "seed": r["seed"],
                  "status": r["status"], "attempts": r["attempts"],
                  "outputs": len(r["output_files"])} for r in records],
    }
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary

def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock", "server"), default="mock")
    parser.add_argument("--server", default="http://127.0.0.1:8188")
    parser.add_argument("--input", default="variants.jsonl")
    parser.add_argument("--template", default="", help="optional API-format workflow JSON; default uses built-in demo template")
    parser.add_argument("--manifest", default="run-manifest.jsonl")
    parser.add_argument("--summary", default="run-summary.json")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--poll", type=float, default=2.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--backoff", type=float, default=1.0)
    parser.add_argument("--fail-once", default="v07", help="comma-separated ids that fail once in mock mode")
    parser.add_argument("--permanent-fail", default="", help="comma-separated ids that always fail in mock mode")
    parser.add_argument("--limit", type=int, default=0, help="process only the first N rows")
    return parser.parse_args(argv)

def main(argv: list[str]) -> int:
    args = parse_args(argv)
    template = json.loads(Path(args.template).read_text(encoding="utf-8")) if args.template else TEMPLATE
    manifest_path = Path(args.manifest)
    rows = load_variants(Path(args.input))
    if args.limit:
        rows = rows[: args.limit]
    latest = read_manifest(manifest_path)
    client_id = str(uuid.uuid4())
    for row in rows:
        outcome = process_row(row, template, args, manifest_path, latest, client_id)
        print(json.dumps(outcome, ensure_ascii=False))
    summary = write_summary(manifest_path, Path(args.summary))
    print(json.dumps({k: summary[k] for k in ("total_records", "succeeded", "failed", "total_attempts", "retried_records", "output_files")}, ensure_ascii=False))
    return 0 if summary["failed"] == 0 else 1

if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except PipelineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
```

### 本机真实输出（mock 模式首次运行）

```
$ python3 practice_e.py --mode mock --input variants.jsonl --manifest run-manifest.jsonl --summary run-summary.json --output-dir outputs --backoff 0
{"input_id": "v01", "job_id": "c4292846fb56b039", "action": "submitted", "attempts": 1}
{"input_id": "v02", "job_id": "14f2fd297a6b27af", "action": "submitted", "attempts": 1}
{"input_id": "v03", "job_id": "b877e95612d618e1", "action": "submitted", "attempts": 1}
{"input_id": "v04", "job_id": "b758813fb62ce33f", "action": "submitted", "attempts": 1}
{"input_id": "v05", "job_id": "77c10bbcd0b72e5e", "action": "submitted", "attempts": 1}
{"input_id": "v06", "job_id": "4723d3740dc13e01", "action": "submitted", "attempts": 1}
{"input_id": "v07", "job_id": "e1293a0418d26601", "action": "submitted", "attempts": 2}
{"input_id": "v08", "job_id": "531c1227a378de85", "action": "submitted", "attempts": 1}
{"input_id": "v09", "job_id": "955b47f29808e03d", "action": "submitted", "attempts": 1}
{"input_id": "v10", "job_id": "ba359e145d6f46c7", "action": "submitted", "attempts": 1}
{"total_records": 10, "succeeded": 10, "failed": 0, "total_attempts": 11, "retried_records": ["v07"], "output_files": 10}
exit=0
```

### 第二次运行（幂等/断点续跑）

```
$ python3 practice_e.py --mode mock --input variants.jsonl --manifest run-manifest.jsonl --summary run-summary.json --output-dir outputs --backoff 0
{"input_id": "v01", "job_id": "c4292846fb56b039", "action": "skip", "attempts": 0}
{"input_id": "v02", "job_id": "14f2fd297a6b27af", "action": "skip", "attempts": 0}
{"input_id": "v03", "job_id": "b877e95612d618e1", "action": "skip", "attempts": 0}
{"input_id": "v04", "job_id": "b758813fb62ce33f", "action": "skip", "attempts": 0}
{"input_id": "v05", "job_id": "77c10bbcd0b72e5e", "action": "skip", "attempts": 0}
{"input_id": "v06", "job_id": "4723d3740dc13e01", "action": "skip", "attempts": 0}
{"input_id": "v07", "job_id": "e1293a0418d26601", "action": "skip", "attempts": 0}
{"input_id": "v08", "job_id": "531c1227a378de85", "action": "skip", "attempts": 0}
{"input_id": "v09", "job_id": "955b47f29808e03d", "action": "skip", "attempts": 0}
{"input_id": "v10", "job_id": "ba359e145d6f46c7", "action": "skip", "attempts": 0}
{"total_records": 10, "succeeded": 10, "failed": 0, "total_attempts": 11, "retried_records": ["v07"], "output_files": 10}
exit=0
```

### 账本第一条记录

```json
{"attempts":1,"duration_s":0.0002,"error":null,"finished_at":"2026-12-17T12:06:57+00:00","input_id":"v01","job_id":"c4292846fb56b039","mode":"mock","model":"sd15-base.safetensors","output_files":["outputs/mock/v01_101.png.txt"],"params":{"cfg":7.0,"height":512,"steps":20,"width":512},"prompt":"a red lighthouse on a rocky coast, dawn","prompt_id":"mock-c4292846fb56b039","seed":101,"started_at":"2026-12-17T12:06:57+00:00","status":"succeeded"}
```

### server 模式验证（未在本机实测）

启动 ComfyUI 并确认 `http://127.0.0.1:8188` 可访问后运行：

```bash
python3 practice_e.py --mode server --server http://127.0.0.1:8188 \
  --input variants.jsonl --manifest run-manifest.jsonl \
  --summary run-summary.json --output-dir outputs \
  --timeout 600 --poll 2 --retries 2
```

**未在本机实测，理论预期行为**：脚本向 `/prompt` 提交 `{"prompt": <渲染后的图>, "client_id": ...}`，轮询 `/history/{prompt_id}` 直到出现结果，检查 `status.completed` 与 `status_str`，从 `outputs[*].images[*]` 读取文件名并用 `/view` 下载到 `outputs/<subfolder>/<filename>`，最后写入账本。验收时检查：`run-manifest.jsonl` 的 `mode` 为 `server`、`prompt_id` 是真实 UUID、`output_files` 指向真实 PNG 且文件非空；若 `/prompt` 返回 400，脚本应以退出码 2 报错并打印 `error` 与 `node_errors`。

</details>

## 排错表

| 症状 | 可能原因 | 处理 |
|---|---|---|
| `error: width/height must be multiples of 8` | 输入尺寸不是 8 的倍数 | 改输入清单或去掉校验（不推荐；很多模型要求对齐） |
| `error: missing parameter 'x' at prompt.6.inputs.text` | 模板用了未定义的占位符 | 在输入清单或 `DEFAULTS` 补字段，或改模板 |
| 所有任务都重新提交 | `job_id` 用到了时间/随机数，或每次 prompt 结构不同 | `job_id` 只由规范化后的 prompt 决定；检查是否把时间戳写进 prompt |
| 任务一直失败但重试不增加 | 抛的是 `PipelineError`（永久错误） | 看 `error` 字段；400 校验错误修输入，不要重试 |
| `POST /prompt rejected (400)` | 模型名不存在、图结构错误、输入类型不符 | 打印响应里的 `node_errors`，对照 `/object_info` 检查节点与输入名 |
| `/history` 查不到任务 | 仍在排队、`prompt_id` 写错、服务重启丢队列 | 先查 `/queue` 确认位置；超时后重新提交会得到新 `prompt_id`，账本按 `job_id` 去重 |
| mock 输出是 `.png.txt` 不是图片 | mock 模式只写占位文件 | 这是预期行为；真实图片只在 server 模式产生 |

## 卡点提示

1. **占位符必须整值**：`"{{seed}}"` 可以保留整数类型；`"seed-{{seed}}"` 会把整段变成字符串，交给 KSampler 时类型不对。拼接放在代码里做。
2. **去重表要在内存中同步更新**：只读一次账本不够，同一批里出现两条相同参数时，第二条仍会提交。每成功一条就把 `entry` 写进 `latest`。
3. **mock 与 server 的 runner 返回结构要统一**：都返回 `(prompt_id, output_files)`，重试与账本逻辑才能共用；否则 server 分支很容易漏记账。
4. **临时错误与永久错误分开**：网络超时、连接中断用 `TransientError` 重试；400 校验失败、history 里 `status_str=error` 用 `PipelineError` 直接失败。
5. **超时是墙钟预算，不是重试次数**：给每条任务设置总超时（如 600 秒）和最大重试次数（如 2 次），两者相乘才是最坏等待时间。

## 加分挑战

- **并发提交**：本地 ComfyUI 按队列执行，但可以并发提交多条并轮流轮询；比较串行与并发提交的总耗时与失败率。注意并发只改变排队与客户端等待，不会让单卡同时跑多份大模型。
- **CSV 输入**：支持 `--input variants.csv`，用 `csv.DictReader` 解析，处理逗号、引号与空字段，并保持与 JSONL 相同的校验。
- **失败补跑**：增加 `--retry-failed`，只重跑账本里 `status=failed` 的任务；成功后如何保留之前的失败记录（追加新行，按 `job_id` 取最后一条）。
- **历史对齐**：账本丢失但 ComfyUI 服务未重启时，用 `/history` 里的 `prompt` 字段重算 `job_id`，尝试恢复“哪些已成功”。
- **SQLite 账本**：把 JSONL 换成 SQLite，按 `model` 与 `status` 做索引查询，并保留导出 JSONL 的功能。

## 自评与自检

评分表（每项 1 分，满分 8 分）：

- [ ] 变体清单 10 条、`id` 唯一、尺寸合法。
- [ ] 模板占位符整值渲染，缺参数与遗留占位符会报错。
- [ ] `job_id` 由解析后 prompt 决定，同批重复与重跑都会跳过。
- [ ] 账本字段齐全，成功与失败都有记录。
- [ ] 重试有上限，临时错误与永久错误分开处理。
- [ ] 汇总文件包含总数、成功、失败、总尝试次数、重试列表、输出数。
- [ ] 非法输入在提交前被拦截并给出清晰错误信息。
- [ ] server 模式路径存在并已按文档在真实 ComfyUI 上验证（或明确标注未实测）。

自检问题（不看代码回答）：

- [ ] 为什么 `job_id` 不能直接用 `input_id`？
- [ ] 第二次运行全部 `skip` 时，账本为什么没有新增行？
- [ ] `v07` 的 `attempts` 是 2，说明状态机经历了哪两步？
- [ ] 如果 `/prompt` 返回 400，`process_row` 会尝试几次？为什么？
- [ ] 把 `width` 从 512 改成 768 后，`job_id` 会变吗？为什么？

→ [Final Project：可复现的角色短片工作流包](./final-project-comfyui-workflow-pack.md)
