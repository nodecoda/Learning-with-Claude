# Ch 25 批处理生产流水线：参数注入、重试、命名与账本

> **目标**：把“在浏览器里点一次 Run”变成可重复、可中断、可审计的批量生产流程：从模板工作流中安全注入参数，用输入清单驱动队列，处理超时与重试，生成规范命名与 manifest 账本，并能估算时间与成本。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15 发布）和 docs.comfy.org 2026-12-17 的 Server API / Workflow API Format 页面为基线。编写环境没有 ComfyUI 运行时与可用 NVIDIA 驱动；本章涉及 ComfyUI server 的调用代码均标注“未在本机实测，理论预期行为”，纯 Python 的占位符替换与 manifest 写入已在本机实际运行并贴出真实输出。

## 为什么需要这个？

单次运行在画布上点 Run 即可，失败了大不了再点一次。做一组 10 张风格统一的角色图、一段 8 个镜头的分镜，或者同一提示词的 20 个种子对比时，手点会暴露三个问题：参数容易漏改，失败后不知道哪条跑过，第二天想复现昨天那批图时找不到当时的确切输入。

在 Server API 出现之前，批量生产只能靠浏览器排队或复制工作流文件。ComfyUI 提供 `/prompt`、`/queue`、`/history` 之后，批处理的瓶颈从“点按钮”变成工程问题：**参数注入是否精确、输出是否可追溯、失败是否可重试、账本是否可信**。这一章不教你新的采样技巧，而是搭一条最小但完整的生产线；它会直接支撑 [练习 E](./practice-e-api-batch-production.md) 与 Final Project。

先划清边界：本章的流水线 **不负责** 评判图片好坏，也不替你决定用哪个模型。它负责把“一批确定的参数”可靠地送进 ComfyUI，并把“发生了什么”写进账本。审美与质量抽检是人工环节，账本让你知道该抽检哪些。

## 先建立直觉

把批量生产想成一条快递分拣线：

```
输入清单 (CSV/JSONL)                   模板工作流 (API JSON)
      │  id,prompt,seed,模型,尺寸…            │  node_id → inputs
      └──────────────┬───────────────────────┘
                     ▼
             参数渲染与校验（按节点 ID 写入字段）
                     │
                     ▼
           job_id 去重 ── 已成功 ──▶ 跳过并记账
                     │
                     ▼
           提交 /prompt → prompt_id → 轮询 /history（超时/重试）
                     │
              ┌──────┴──────┐
              ▼             ▼
        记录/下载输出    失败分类：可重试 / 永久失败
              └──────┬──────┘
                     ▼
        manifest.jsonl（追加写，一行一条）→ 汇总表 + 人工抽检
```

先定义三个术语：

- **API prompt JSON**：从 ComfyUI 前端 `File → Export Workflow (API)` 导出的格式，顶层键是节点 ID（字符串），每个节点有 `class_type` 和 `inputs`，不含画布坐标与颜色。它与平时保存的 UI 工作流 JSON 不是同一种格式，区别见 [Ch 24](./24-server-api-and-api-json.md)。
- **输入清单（input manifest / batch list）**：一批任务的参数表，每行一条任务，至少包含 `id` 和 `prompt`。
- **账本（run manifest）**：记录每条任务实际发生了什么，包括 `job_id`、`prompt_id`、seed、参数、输出文件、耗时与状态，是断点续跑和事后复现的依据。

两个清单名字类似，方向相反：输入清单是“我要做什么”，账本是“我实际做了什么”。不要把它们混成同一个文件。

## 把模板工作流参数化

参数化有两个流派：**字符串占位符** 与 **按节点定位写字段**。实际生产里两者一起用：模板中用占位符标出可变量，运行时渲染成具体值，再对少数动态字段做定点写入。

### 用节点 ID 定位字段

API prompt JSON 的结构如下（节选自官方 Workflow API Format 文档的 SD1.5 示例）：

```json
{
  "3": {"class_type": "KSampler", "inputs": {
    "seed": 156680208700286, "steps": 20, "cfg": 8, "sampler_name": "euler",
    "scheduler": "normal", "denoise": 1, "model": ["4", 0], "positive": ["6", 0],
    "negative": ["7", 0], "latent_image": ["5", 0]}},
  "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a glass bottle landscape", "clip": ["4", 1]}}
}
```

节点 ID 是字符串；`["4", 0]` 表示连线，绝不能当作普通值覆盖。注入函数要检查目标字段是不是 list，如果是连线就报错，而不是把 seed 写进连线里。

### 占位符方案与边界

推荐在模板值里使用 **整值占位符** `{{name}}`：

| 模板写法 | 渲染结果 | 是否推荐 | 原因 |
|---|---|---|---|
| `"seed": "{{seed}}"` | `"seed": 42` | 推荐 | 整值替换可保留 int/float 类型 |
| `"text": "{{prompt}}"` | `"text": "a lighthouse"` | 推荐 | 一次替换整段文本，不做子串扫描 |
| `"text": "style: {{prompt}}, 8k"` | 部分嵌入 | 不推荐 | 需要额外定义拼接和转义规则，易留下半截占位符 |
| `"filename_prefix": "run-{{id}}"` | 部分嵌入 | 不推荐 | 可改由代码拼好后整体传入 |

整值占位符有三个好处：类型明确（`int` 仍是 `int`）、可以检测“缺参数”和“留下未渲染占位符”、不会把提示词里碰巧出现的数字当成变量。缺点是不够灵活；拼接逻辑放在 Python 里，拼好后再作为整体值注入。

### 为什么不要对序列化 JSON 做字符串替换

常见错误是把模板 `json.dumps` 成字符串后直接 `text.replace("42", "99")`。如果提示词里正好有 `apartment 42`，它会被一起改掉；如果 seed 是 `4`，所有 `4` 都会中枪。本机实测对照：

```python
import json
tpl = {"6": {"class_type": "CLIPTextEncode", "inputs": {"text": "apartment 42, window light"}}}
raw = json.dumps(tpl, ensure_ascii=False)
print("targeted:", json.loads(raw)["6"]["inputs"]["text"])
print("global replace:", json.loads(raw.replace("42", "99"))["6"]["inputs"]["text"])
```

真实输出：

```
targeted: apartment 42, window light
global replace: apartment 99, window light
```

正确做法是 `set_input(prompt, node_id, input_name, value)`：先确认节点存在、输入字段存在、字段不是连线，再赋值。这样模板节点改名或导出漏节点时会立刻报错，而不是悄悄生成一份错误的工作流。

## 输入清单设计

输入清单建议用 JSONL（每行一个 JSON 对象）：字段类型天然保留，便于逐行追加和流式读取。CSV 适合非程序员编辑，但要注意数字、布尔与空值的解析，且提示词里的逗号与换行需要正确加引号。

| 字段 | 必填 | 类型 | 说明 |
|---|---|---|---|
| `id` | 是 | string | 批内唯一，用于文件名、日志与人工对照；不要用行号代替 |
| `prompt` | 是 | string | 正向提示词 |
| `negative` | 否 | string | 负向提示词，模板有默认值时可省略 |
| `seed` | 是 | int | 固定种子；随机种子应在生成清单时确定并写回 |
| `model` | 是 | string | checkpoint 文件名，必须与 `models/checkpoints/` 中实际文件名一致 |
| `width`, `height` | 是 | int | 像素尺寸；常见模型要求为 8 的倍数，写入前校验 |
| `steps`, `cfg` | 否 | int/float | 采样参数；默认值写在模板或代码里，不要散落各处 |
| `output_name` | 否 | string | 输出前缀；留空时按 `run/{id}_{seed}` 生成 |

一个正常行与一个失败行：

```jsonl
{"id": "001", "prompt": "a lighthouse on a cliff, overcast light", "seed": 42, "model": "sd15-base.safetensors", "width": 512, "height": 512, "steps": 20, "cfg": 7.0}
{"id": "002", "prompt": "a lighthouse on a cliff", "seed": 43, "model": "sd15-base.safetensors", "width": 513, "height": 512}
```

第二行会在提交前被尺寸校验拦下。**永远在提交前校验**：提交后再发现参数错，既要等队列跑完，又会在账本里留下垃圾记录。至少检查：`id` 唯一、必填字段齐全、整数可解析、尺寸为 8 的倍数、模型文件名存在于可用列表、提示词非空。

## 输出命名与目录结构

批处理最常见的生产事故不是生成失败，而是覆盖。ComfyUI 的 `SaveImage` 节点会在 `filename_prefix` 后追加计数后缀；不同任务共用同一个前缀时，文件会堆在同一目录，靠末尾数字区分，难以对照输入清单。让前缀携带任务标识：

```
outputs/
├── batch-2026-12-17-lighthouse/v01/v01_101_00001_.png
├── batch-2026-12-17-lighthouse/v02/...
├── run-manifest.jsonl
└── run-summary.json
```

命名约定建议写成文档并让脚本强制：

- 目录：`batch-<日期或批次名>/<input_id>/`
- 前缀：`<batch>/<input_id>_<seed>`
- 实际文件名以 ComfyUI 返回值为主：从 `/history` 的 `outputs[*].images[*]` 读取 `filename`、`subfolder`、`type`，再调用 `/view` 下载。**不要自己猜文件名**，计数器后缀和子目录由服务端决定。

## 提交、轮询、超时、重试、去重与断点续跑

ComfyUI 本地服务默认监听 `http://127.0.0.1:8188`。与批处理相关的核心路由（以 v0.49.0 `server.py` 与官方 Server Routes 文档为准）：

| 路由 | 方法 | 用途 | 批处理关心什么 |
|---|---|---|---|
| `/prompt` | POST | 提交 prompt | 请求体 `{"prompt": {...}, "client_id": "..."}`；返回 `prompt_id`、`number`、`node_errors` |
| `/history/{prompt_id}` | GET | 查询任务结果 | 完成后包含 `outputs` 与 `status`（`completed`、`status_str`、`messages`） |
| `/queue` | GET | 查看运行/等待队列 | 返回 `queue_running` 与 `queue_pending`，用于诊断堆积 |
| `/view` | GET | 下载输出 | 参数 `filename`、`subfolder`、`type` |
| `/interrupt` | POST | 中断当前执行 | 用于人工取消，不用于普通重试 |

任务状态机：`pending → queued → running → succeeded`；运行中可能落入 `failed(permanent)`（记失败，人工处理）或 `failed(transient)`（退避后重试）；提交时 400 校验失败属于 `rejected`，不重试，修输入。

`/prompt` 返回 400 时，响应里有 `error` 与 `node_errors`，属于 **永久失败**：参数、模型名或图连错，重试不会变好。网络超时、连接被拒、`/history` 暂时查不到，属于 **临时失败**：可以退避重试。运行结束后 history 里 `status.status_str == "error"` 也是永久失败，除非错误明确是显存不足等可恢复条件。

### 去重与断点续跑

去重键不要用输入清单的 `id`，因为同一条 `id` 改一个参数就是另一份工作。用**解析后完整 prompt 的规范化哈希**做 `job_id`：

```python
def job_id(prompt):
    canonical = json.dumps(prompt, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
```

同一输入重复出现会得到同一 `job_id`；修改 seed 或提示词会得到新 `job_id`。运行前读取账本，`status == "succeeded"` 的 `job_id` 直接跳过；`failed` 的可以重试。每成功一条立刻追加账本，进程被杀后再启动也能从断点继续。

ComfyUI v0.49.0 的 `/prompt` 也接受可选 `prompt_id`（必须是规范 UUID），省略时由服务端生成。自己指定 UUID 可以让提交在服务端也具备幂等语义，但**服务端不会自动回放已有结果**，重复提交同一 `prompt_id` 的行为取决于当前服务端实现。跨重启、跨机器的可靠去重仍应落在自己的账本上。若用官方 `comfy-sdk`，它的 `Idempotency-Key` 语义是“重复使用即拒绝（422）”，不是回放；遇到该错误应查询已有 job，而不是再次提交，详见官方 SDK 文档。

## manifest / 账本设计

JSONL 一行一条记录，只追加、不原地修改；读取时按 `job_id` 取最后一条。推荐字段：

| 字段 | 说明 |
|---|---|
| `job_id` | 解析后 prompt 的哈希前 16 位十六进制 |
| `input_id` | 输入清单里的 `id` |
| `prompt_id` | ComfyUI 返回的 prompt 标识；mock 模式下为 `mock-<job_id>` |
| `seed` | 实际使用的种子，整数 |
| `model` | 实际使用的 checkpoint 文件名 |
| `prompt` | 正向提示词原文（含敏感信息时可只存哈希） |
| `params` | `width`、`height`、`steps`、`cfg` 等对象 |
| `output_files` | 输出文件路径列表，来自 `/history` 与下载结果 |
| `status` | `succeeded` / `failed` |
| `attempts` | 尝试次数，大于 1 表示经历过重试 |
| `started_at` / `finished_at` | ISO 8601 时间戳（UTC） |
| `duration_s` | 该条任务墙钟耗时（秒） |
| `error` | 失败原因；成功为 `null` |

### 什么时候换成 SQLite

JSONL 在几千条以内读起来方便、可以直接 `grep`、适合放进 Git 或归档。超过几万条、需要并发写入、要按状态/模型/日期筛选统计时，换 SQLite：建一张 `jobs` 表，以 `job_id` 为主键，保留上表同名字段，`params` 与 `output_files` 存 JSON 文本；用 `INSERT ... ON CONFLICT(job_id) DO UPDATE` 实现“最后一次结果覆盖”。无论选哪种，原则都一样：**账本是唯一事实来源，输出目录不是**。缩略图和磁盘文件都可能被手动改名，只有账本记录了你提交了什么、服务端返回了什么。

## 本地实测：占位符替换与 manifest 写入

下面的脚本只依赖 Python 标准库，不导入 torch 或 ComfyUI。它实现整值占位符渲染、定点注入、`job_id` 去重、同批重复跳过、失败重试与 JSONL 账本追加。以下为本机 Python 3 实际运行结果。

```python
import copy, hashlib, json, re
from pathlib import Path

TEMPLATE = {
    "3": {"class_type": "KSampler", "inputs": {"seed": "{{seed}}", "steps": "{{steps}}", "cfg": "{{cfg}}",
          "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0, "model": ["4", 0],
          "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]}},
    "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "{{model}}"}},
    "5": {"class_type": "EmptyLatentImage", "inputs": {"width": "{{width}}", "height": "{{height}}", "batch_size": 1}},
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt}}", "clip": ["4", 1]}},
    "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{negative}}", "clip": ["4", 1]}},
    "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
    "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "{{output_name}}", "images": ["8", 0]}},
}
PLACEHOLDER = re.compile(r"^\{\{(\w+)\}\}$")
DEFAULTS = {"prompt": "a lighthouse on a cliff, overcast light", "negative": "text, watermark",
            "seed": 42, "model": "sd15-base.safetensors", "width": 512, "height": 512,
            "steps": 20, "cfg": 7.0, "output_name": "batch/item"}
INT_FIELDS = {"seed", "width", "height", "steps"}

def render_template(value, params, path="prompt"):
    if isinstance(value, dict):
        return {k: render_template(v, params, f"{path}.{k}") for k, v in value.items()}
    if isinstance(value, list):
        return [render_template(v, params, f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, str):
        m = PLACEHOLDER.match(value)
        if m:
            if m.group(1) not in params:
                raise KeyError(f"missing parameter {m.group(1)!r} at {path}")
            return params[m.group(1)]
        if re.findall(r"\{\{\w+\}\}", value):
            raise ValueError(f"partial placeholder at {path}")
    return value

def set_input(prompt, node_id, input_name, value):
    if node_id not in prompt or input_name not in prompt[node_id]["inputs"]:
        raise KeyError(f"{node_id}.{input_name} not in template")
    if isinstance(prompt[node_id]["inputs"][input_name], list):
        raise ValueError(f"{node_id}.{input_name} is a link, not a widget")
    prompt[node_id]["inputs"][input_name] = value

def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def job_id(prompt):
    return hashlib.sha256(canonical(prompt).encode()).hexdigest()[:16]

def build_prompt(row, template=TEMPLATE):
    merged = copy.deepcopy(DEFAULTS)
    merged.update({k: v for k, v in row.items() if k in DEFAULTS and v not in (None, "")})
    for key in INT_FIELDS:
        merged[key] = int(merged[key])
    merged["cfg"] = float(merged["cfg"])
    out = render_template(copy.deepcopy(template), merged)
    if row.get("override_seed") is not None:
        set_input(out, "3", "seed", int(row["override_seed"]))
    return out, merged

def append_manifest(path, entry):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(canonical(entry) + "\n")

def load_manifest(path):
    p = Path(path)
    if not p.exists():
        return {}
    return {json.loads(l)["job_id"]: json.loads(l)
            for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}

def run_rows(rows, manifest_path, runner):
    done = load_manifest(manifest_path)
    results = []
    for row in rows:
        prompt, params = build_prompt(row)
        jid = job_id(prompt)
        if jid in done and done[jid]["status"] == "succeeded":
            results.append({"job_id": jid, "input_id": row["id"], "action": "skip_duplicate"})
            continue
        for attempt in range(1, 4):
            try:
                outputs = runner(row, prompt, attempt)
                entry = {"job_id": jid, "input_id": row["id"], "seed": params["seed"],
                         "model": params["model"],
                         "params": {k: params[k] for k in ("width", "height", "steps", "cfg")},
                         "status": "succeeded", "attempts": attempt, "output_files": outputs, "error": None}
                append_manifest(manifest_path, entry)
                done[jid] = entry
                results.append({"job_id": jid, "input_id": row["id"], "action": "submitted",
                                "attempts": attempt, "outputs": len(outputs)})
                break
            except RuntimeError as exc:
                last_error = str(exc)
        else:
            entry = {"job_id": jid, "input_id": row["id"], "status": "failed",
                     "attempts": attempt, "error": last_error, "output_files": []}
            append_manifest(manifest_path, entry)
            done[jid] = entry
            results.append({"job_id": jid, "input_id": row["id"], "action": "failed", "attempts": attempt})
    return results

ROWS = [
    {"id": "001", "prompt": "a lighthouse on a cliff, overcast light", "seed": 42, "steps": 20},
    {"id": "002", "prompt": "a lighthouse on a cliff, golden hour", "seed": 43, "steps": 20, "width": 768, "height": 512},
    {"id": "003", "prompt": "a lighthouse on a cliff, golden hour", "seed": 43, "steps": 20, "width": 768, "height": 512},
    {"id": "004", "prompt": "a lighthouse on a cliff, night", "seed": 44, "steps": 24, "override_seed": 1234},
]
calls = {"n": 0}

def mock_runner(row, prompt, attempt):
    calls["n"] += 1
    if row["id"] == "004" and attempt < 2:
        raise RuntimeError("simulated GPU OOM")
    prefix = prompt["9"]["inputs"]["filename_prefix"]
    return [f"outputs/{row['id']}_{prefix.replace('/', '_')}_{prompt['3']['inputs']['seed']}.png"]

if __name__ == "__main__":
    manifest = "run-manifest.jsonl"
    Path(manifest).unlink(missing_ok=True)
    print("== first pass")
    for r in run_rows(ROWS, manifest, mock_runner):
        print(json.dumps(r, ensure_ascii=False))
    print("== second pass (resume)")
    for r in run_rows(ROWS, manifest, mock_runner):
        print(json.dumps(r, ensure_ascii=False))
    print("== manifest lines:", len(load_manifest(manifest)), "runner calls:", calls["n"])
    print("== job 002 seed:", build_prompt(ROWS[1])[0]["3"]["inputs"]["seed"],
          "== job 004 seed:", build_prompt(ROWS[3])[0]["3"]["inputs"]["seed"])
```

真实输出：

```
== first pass
{"job_id": "bfa47032da946534", "input_id": "001", "action": "submitted", "attempts": 1, "outputs": 1}
{"job_id": "e0f7bc995f08f673", "input_id": "002", "action": "submitted", "attempts": 1, "outputs": 1}
{"job_id": "e0f7bc995f08f673", "input_id": "003", "action": "skip_duplicate"}
{"job_id": "0c0d3c58072f5a03", "input_id": "004", "action": "submitted", "attempts": 2, "outputs": 1}
== second pass (resume)
{"job_id": "bfa47032da946534", "input_id": "001", "action": "skip_duplicate"}
{"job_id": "e0f7bc995f08f673", "input_id": "002", "action": "skip_duplicate"}
{"job_id": "e0f7bc995f08f673", "input_id": "003", "action": "skip_duplicate"}
{"job_id": "0c0d3c58072f5a03", "input_id": "004", "action": "skip_duplicate"}
== manifest lines: 3 runner calls: 4
== job 002 seed: 43 == job 004 seed: 1234
```

输出暴露了三个细节：`003` 与 `002` 参数完全相同，`job_id` 相同，同批内被跳过；`004` 通过 `override_seed` 覆盖了占位符渲染结果，最终 seed 是 `1234`；断点续跑第二次运行没有调用 runner。

## 调用 ComfyUI server 的代码（未在本机实测）

以下为最小 HTTP 客户端骨架，只使用标准库。**未在本机实测，理论预期行为**；验证方法：启动 ComfyUI（`python main.py --port 8188`），导出你的 API prompt JSON 保存为 `prompt.json`，运行后检查 `outputs/` 与 `run-manifest.jsonl`。

```python
import json, time, urllib.request, uuid
SERVER = "http://127.0.0.1:8188"

def post_prompt(prompt, client_id):
    body = json.dumps({"prompt": prompt, "client_id": client_id}).encode("utf-8")
    req = urllib.request.Request(f"{SERVER}/prompt", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())["prompt_id"]

def wait_result(prompt_id, timeout=600, poll=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with urllib.request.urlopen(f"{SERVER}/history/{prompt_id}", timeout=30) as resp:
            history = json.loads(resp.read())
        if prompt_id in history:
            return history[prompt_id]
        time.sleep(poll)
    raise TimeoutError(f"no history for {prompt_id} after {timeout}s")

prompt = json.load(open("prompt.json", encoding="utf-8"))
prompt_id = post_prompt(prompt, str(uuid.uuid4()))
print(wait_result(prompt_id)["status"]["status_str"])
```

验证时重点看三件事：`status.completed` 为 `True` 且 `status_str` 为 `success`；`outputs` 里能看到 SaveImage 节点返回的 `images` 列表；网络断开或服务重启时抛出的异常能被外层重试循环正确分类。

## 失败与人工抽检

批处理把失败从“屏幕上的红框”变成“账本里的一行”。建议按下表处理：

| 现象 | 分类 | 动作 |
|---|---|---|
| `/prompt` 返回 400，`node_errors` 指模型不存在 | 永久失败 | 修正模型名或下载模型，不重试本条 |
| `/prompt` 连接被拒 | 临时失败 | 检查服务是否启动，退避重试 |
| 提交后长时间无 `/history` | 超时 | 查询 `/queue` 确认是否排队；可中断并重试，避免无限等 |
| history 中 `status_str=error`、显存不足 | 视情况 | 降低分辨率/批大小后作为新 `job_id` 重跑，不原样死循环 |
| 出图成功但内容跑偏 | 质量问题 | 不进失败账本；标记为待人工抽检 |

人工抽检不要随机翻目录。按账本抽三类：所有 `attempts > 1` 的任务（重试可能带来状态差异）、每个模型/seed 区间的首尾样本、输出文件数为 0 或异常的记录。抽检结果另写 `qa-notes.md`，不要改账本里的机器字段。

## 成本与时间估算

批处理前先算一笔粗账，避免跑到一半发现显存爆了或云 GPU 费用超预算：

- **单条耗时** $t = t_{\text{load}} + t_{\text{sample}} + t_{\text{decode}} + t_{\text{save}}$。首次任务还包含模型加载；同一 checkpoint 连续跑时缓存可摊薄加载时间，但显存卸载策略会改变这个假设（见 Ch 22）。
- **总墙钟时间** ≈ 队列前等待 + 第一条加载 + 后续各条采样/解码/保存 + 失败重试次数 × 单条耗时。用本机实测的单条时间代入，不要用教程里的数字。
- **云 GPU 成本** ≈ 总墙钟小时 × 单价。排队等待与失败重试都计费；按小时计费的实例上，批大小与并发设置比“多开几个浏览器标签”更影响总成本。
- **存储** ≈ 单张文件大小 × 条数 × (1 + 重试留存比例)。PNG 与视频镜头差异很大，先跑 1 条量一下。

先在 1 条上测 `duration_s`，再跑 10 条看方差，最后决定整批规模。账本里的 `duration_s` 就是你的实测样本。

## 对比与取舍：Comfy SDK / comfy-cli / 原生 HTTP

| 方式 | 适合场景 | 优点 | 限制 |
|---|---|---|---|
| 原生 HTTP（`/prompt` + `/history`） | 学习原理、完全控制重试与账本、无第三方依赖 | 行为透明，直接对应服务端路由 | 超时、重试、下载、日志都要自己写 |
| `comfy-cli` | 安装/更新、快照、单条命令跑工作流、模板与 slot 编辑 | 一条命令跑 API/UI 工作流，支持 `--json`/NDJSON 事件、`--where local\|cloud` | 批量循环、业务账本与去重仍要外层脚本；命令细节随版本变化 |
| `comfy-sdk`（Python/TypeScript） | 对 Comfy Cloud、Comfy API deployment 或带 `comfy-api-proxy` 的自托管服务做应用集成 | 资产上传、job 状态、事件流、幂等键、错误分类等封装 | v2 API 与自托管代理是另一层；本地未装代理时不能直接连 `:8188`；需 `pip install comfy-sdk` |

先选原生 HTTP 把账本和重试逻辑跑通，再根据部署形态决定是否换 SDK 或 CLI。不要把 SDK 当成本地 `:8188` 的薄封装：官方文档明确区分 Comfy Cloud / Comfy API v2 客户端与本地 ComfyUI Server API；自托管要跑 `comfy-api-proxy` 才暴露 v2 接口。具体以你安装版本的官方文档为准。

## 底层机制：它是怎么运行的？

把一次批处理拆成服务端与客户端两条时间线，就能解释为什么账本必须由客户端维护：

```
客户端                          ComfyUI 服务端
  │ POST /prompt {prompt}           │
  ├────────────────────────────────▶│ 校验图与输入；入队
  │◀──── {prompt_id, number} ───────┤ (number 是队列顺序)
  │                                 │ PromptExecutor 取出任务
  │ GET /history/{prompt_id}        │ 拓扑执行节点；命中缓存则复用
  ├────────────────────────────────▶│ 写出 outputs（SaveImage 落盘）
  │◀──── {} 或 {prompt_id: {...}} ──┤ 完成后写入 history
  │ GET /view?filename=...          │
  ├────────────────────────────────▶│ 返回文件字节
```

服务端只保留有限历史（`execution.py` 中按 `MAXIMUM_HISTORY_SIZE` 淘汰），队列状态在服务重启后会丢失。客户端看到的 `prompt_id` 是服务端任务标识，不是你的业务主键。因此：

1. **业务主键用 `job_id`**：由解析后的完整 prompt 决定，跨服务重启、跨机器都稳定。
2. **服务端执行是异步的**：`POST /prompt` 成功只代表进入队列，不代表生成成功；必须查 `/history` 或 WebSocket 事件直到终态。
3. **缓存按节点输入签名命中**：相同节点、相同输入在服务端可能直接复用缓存，相同 prompt 的第二次运行很快，但输出位置与文件名仍可能不同；账本记录实际返回的路径。
4. **失败发生在不同层**：校验失败在入队前（400），执行失败在 history 的 `status`，网络失败在客户端。三类错误的重试策略不同，混在一起重试会把参数错误变成死循环。

## 踩雷集锦

1. **“把模板当字符串整段 replace 最快” → 会误伤提示词里的数字和子串。**
   提示词中有 `apartment 42`、文件名里有 `4` 时，全局替换会改掉不相关字段。用整值占位符加节点定点写入，并在提交前断言关键字段等于预期值。

2. **“提交成功就等于生产成功” → `/prompt` 只返回入队信息。**
   `prompt_id` 返回后任务可能仍在排队或执行失败。必须轮询 `/history` 或监听 WebSocket，确认 `status.completed` 与 `status_str`。

3. **“失败就无限重试直到成功” → 校验错误重试一万次也不会变好。**
   400 与图结构错误是永久失败；只有网络超时、连接中断、暂时查不到 history 才值得重试。给重试设上限，并把失败原因写进账本。

4. **“输出都在 output/ 里，不需要账本” → 服务端历史会淘汰，目录会被手工改动。**
   ComfyUI 的 history 有容量上限，服务重启后队列消失；输出目录里可能混入其他工作流的文件。账本把输入、prompt_id、输出路径和状态绑定在一起。

5. **“去重用输入清单的 id 就够了” → 同一个 id 改参数后会被误判为已完成。**
   `id` 是人工标签，不是内容指纹。用解析后 prompt 的规范化哈希作为 `job_id`，参数变了就是新任务。

6. **“并发提交越多越快” → 本地 8GB 显存下并发只会在队列里堆积。**
   ComfyUI 本地服务按队列顺序执行任务；并发提交主要增加等待和失败面，不会让单张 GPU 同时跑多份大模型。先测单条耗时，再决定批大小。

## 进阶：再往深一层

- **把账本做成可重放输入**：账本保存了 `seed`、`model`、`params` 与完整 prompt，可以写一个小工具把任意成功记录还原成 API prompt JSON，单独重跑验证复现性。
- **区分“批次”与“实验”**：批次是一次生产运行，实验是一次参数对照。给批次加 `batch_id` 与 `git_commit`，给实验加 `experiment_id` 与假设说明，查询时才能回答“这 20 张里哪组参数最好”。
- **输出下载失败也要记账**：生成成功后 `/view` 下载失败时，记录 `status=succeeded` 但 `output_files=[]` 与 `error` 说明，下次只补下载而不重新生成。
- **连到远端或云端时先确认 API 形态**：Comfy Cloud / Comfy API v2 走 `comfy-sdk` 或 v2 端点，本地 `:8188` 走 Server API；认证、幂等和错误结构不同。WebSocket 的 `executing`、`executed`、`execution_success` 事件可作为轮询的替代或补充。

## 动手练习

1. 用本章的占位符函数渲染一个含 20 条记录的 JSONL，要求每条都有唯一 `id`、固定 `seed` 和合法尺寸；验收：脚本对缺失参数、遗留占位符、连线字段被覆盖三类错误都能报错退出。
2. 构造两条参数完全相同、`id` 不同的输入，确认同批运行只提交一次并在第二次被跳过；验收：账本中只有一条 `succeeded` 记录。
3. 模拟一条任务前两次失败、第三次成功，确认账本记录 `attempts: 3` 且最终 `status: succeeded`；再模拟一条永久失败，确认不会重试超过上限。
4. 在你的 ComfyUI 上导出 API workflow，替换本章 server 代码中的 `prompt.json`，实际跑 2 条并检查 `/history` 返回的 `outputs` 结构；验收：账本里的 `output_files` 与磁盘文件一一对应。
5. 给账本加一个查询脚本，按 `model` 汇总成功条数、平均 `duration_s` 和重试次数。

## 本章重点整理

- 批量生产的关键不是循环调用 API，而是把 **模板参数化、输入校验、去重、重试、命名、账本** 六件事分开做好。
- API prompt JSON 用节点 ID 定位字段；占位符必须是整值；禁止对序列化 JSON 做全局字符串替换。
- 输入清单是“要做什么”，账本是“实际做了什么”；账本只追加，按 `job_id` 取最后结果。
- `job_id` 应由解析后的完整 prompt 规范化哈希得到，而不是输入行号或人工 `id`。
- `/prompt` 只保证入队；完成状态、输出文件列表必须从 `/history` 或 WebSocket 事件获取。
- 400 校验错误是永久失败，网络与超时是临时失败；重试要有上限与退避。
- 本地 `:8188` 的 Server API 与 `comfy-sdk` 面向的 Comfy API v2 不是同一层接口；选型前核对部署形态。
- 时间与成本按实测单条耗时估算，排队与重试都计入总预算。

## 自我检核

- [ ] 不看笔记，能否说明为什么不能用 `json.dumps(template).replace(...)` 注入参数？
- [ ] 给定一份输入清单和一份账本，你能判断某条记录为什么会被跳过或重试吗？
- [ ] `job_id` 与 `prompt_id` 各自解决什么问题？服务重启后哪一个仍然有效？
- [ ] 如果 `/prompt` 返回 400，你会先检查哪些字段，而不是直接重试？
- [ ] 账本里 `status=succeeded` 但 `output_files=[]` 意味着什么？下一次运行应该怎么处理？
- [ ] 你能写出时间估算公式，并指出其中哪些项需要本机实测而不是照抄？
- [ ] 在什么情况下应该从原生 HTTP 换到 `comfy-sdk` 或 `comfy-cli`？换之前要确认什么？

## 延伸阅读

- **[ComfyUI Server API Routes](https://docs.comfy.org/development/comfyui-server/comms_routes)**
  - 读“Built in routes”整张路由表，重点看 `/prompt`、`/history`、`/queue`、`/view`；能确认每个端点的职责与返回结构。前提：已了解 API prompt JSON 与本地服务端口。
- **[ComfyUI Server API Examples](https://docs.comfy.org/development/comfyui-server/api-examples)**
  - 读 Method 1 与 Method 2 的 Python 代码，以及 WebSocket 等待完成的方式；能对照本章的轮询实现理解事件驱动替代方案。前提：会读基础 Python 与 HTTP。
- **[Workflow API Format](https://docs.comfy.org/development/api-development/workflow-api-format)**
  - 读“Save Format vs API Format”和示例 JSON；能区分 UI 保存格式与提交格式，避免导出错文件。前提：在 ComfyUI 中保存过至少一条工作流。
- **[Comfy SDKs: Python and TypeScript Clients](https://docs.comfy.org/development/api-development/sdks)**
  - 读“Choosing a base URL”“Retrying a submit: the idempotency key”“Failure categories”；能理解云端/代理客户端与本地 Server API 的边界，以及幂等键为什么是拒绝而不是回放。前提：知道批处理的基本流程。
- **[ComfyUI execution.py（v0.49.0）](https://github.com/Comfy-Org/ComfyUI/blob/v0.49.0/execution.py)**
  - 读 `PromptQueue.task_done` 与 history 写入部分；能理解为什么服务端 history 不能当永久账本。前提：能读简单 Python 类与字典结构。

→ [Ch 26 自定义节点与核心阅读：V3 节点、执行模型与最小扩展](./26-custom-nodes-and-core-reading.md)
