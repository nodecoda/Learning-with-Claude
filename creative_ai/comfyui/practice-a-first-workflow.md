# 练习 A：拆解并重建第一条工作流

> **任务目标**：在不回看 Ch 03 的前提下，从空白画布重建 7 节点、9 连线的 SD1.5 文生图工作流；标注每个节点的输入、输出与数据类型；完成 4–6 组单变量对照实验并提交可复现的 JSON、截图与实验表。

> **环境**：ComfyUI v0.49.0（2026-12-15 发布）与 docs.comfy.org 截至 2026-12-17 的页面。编写环境没有可用的 NVIDIA 驱动，也没有安装 ComfyUI；本练习中的运行结果、报错文本与耗时均属于未在本机实测的理论预期行为（关键处另有标注），你需要用自己的运行记录替换占位内容。

> **前置知识**：完成 Ch 01–Ch 04；知道节点、连线、widget、input/output slot、MODEL/CLIP/VAE/CONDITIONING/LATENT/IMAGE 等类型，以及 `KSampler` 的基本参数含义。

## 任务说明

这次练习分三部分，按顺序做，不要先看文末的隐藏参考解答：

1. **盲建**：关闭 Ch 03，从空白画布放置 7 个节点、连好 9 条线，跑出第一张 512×512 图。
2. **标注**：为每个节点写清输入槽、输出槽、widget 的类型与含义，形成 `node_types.md`。
3. **单变量实验**：固定基线后，做 4–6 组只改一个变量的对照，记录参数、耗时、输出文件与观察，形成 `experiment_table.csv`。

允许查 `docs.comfy.org` 的节点文档和本课 Ch 01、Ch 02、Ch 04；不允许照抄 Ch 03 的步骤。卡住时先看“卡点提示”，仍卡住再打开隐藏参考。

## 为什么这个练习这样设计

- **盲建**逼你主动回忆节点关系，而不是跟着步骤机械点击。能在空白画布上复现，才说明 Ch 01–Ch 03 的心智模型真的装进了脑子。
- **类型标注**把“连上线了”升级为“知道为什么这条线能接”。写出每个端口的类型后，类型错误和缺必填输入都会变成可预测的事件。
- **单变量实验**训练因果判断。把 CFG、steps、seed 混在一起改，得到的只是“这张图不一样”，无法指导下一次选择。
- **证据打包**模拟真实协作：别人拿到你的 JSON、截图、输出和表格，能否复现同一结果，是工作流能不能当资产的分水岭。

## 交付清单（精确）

在工作目录下新建 `practice-a/`，按下面结构提交：

```text
practice-a/
├── workflow.json          # 必须：UI Workflow JSON（Ctrl+S 或 File → Export）
├── node_types.md          # 必须：7 个节点的输入/输出/widget 类型标注
├── screenshot_canvas.png  # 必须：整张画布截图，7 节点 9 连线清晰可见
├── experiment_table.csv   # 必须：1 条基线 + 4–6 组单变量对照
├── outputs/               # 必须：实验表中引用的生成 PNG（5–7 张）
└── reflection.md          # 必须：结论、异常与下一次假设（各 1 段）
```

各文件的最低要求：

| 文件 | 内容要求 | 不合格示例 |
|---|---|---|
| `workflow.json` | UI 格式；`nodes` 恰好 7 个、`links` 恰好 9 条；无额外 Note/Primitive/Reroute 节点 | 只交 API prompt；或把节点画在同一个 PNG 截图里却不交 JSON |
| `node_types.md` | 逐节点列出输入槽名/类型、输出槽名/类型、widget 名/类型；至少覆盖隐藏参考中的全部端口 | 只写“输入模型、输出图片”，没有数据类型 |
| `screenshot_canvas.png` | 无选中节点、按 `.` 适配视图后的完整画布；节点标题、参数与 9 条线可辨认；无红色错误边框 | 只截局部；节点被侧栏遮住；图片模糊到读不出参数 |
| `experiment_table.csv` | 使用下方固定列名；每行只相对基线改一个字段；`control_after_generate` 列为 `Keep`；输出文件列与实际文件一致 | 一行改了两个参数；种子列每次不同却把差异归给 CFG |
| `outputs/` | 实验表中 `output_file` 指向的 PNG 全部存在；至少包含基线图 | 只交截图，不交生成文件；文件名与表格不一致 |
| `reflection.md` | 写出每个变量的观察结论、一次失败/边界测试的实际结果，以及下一轮想验证的假设 | 只有“效果不错”之类无证据描述 |

## 精确规格

### 节点与连线

基线工作流必须包含以下 7 个节点（6 种类型），节点标题可以保持默认，也可以重命名，但 `type`/`class_type` 不能变：

| 节点（UI 名） | 类名 | 数量 | 必填输入 / 关键控件 | 输出 |
|---|---|---|---|---|
| `Load Checkpoint` | `CheckpointLoaderSimple` | 1 | `ckpt_name`（COMBO，来自 `models/checkpoints`） | MODEL、CLIP、VAE |
| `CLIP Text Encode (Prompt)` | `CLIPTextEncode` | 2 | `text`（STRING）、`clip`（CLIP） | CONDITIONING |
| `Empty Latent Image` | `EmptyLatentImage` | 1 | `width`（INT，步长 8）、`height`（INT，步长 8）、`batch_size`（INT） | LATENT |
| `KSampler` | `KSampler` | 1 | `model`、`positive`、`negative`、`latent_image`；`seed`、`steps`、`cfg`、`sampler_name`、`scheduler`、`denoise` | LATENT |
| `VAE Decode` | `VAEDecode` | 1 | `samples`（LATENT）、`vae`（VAE） | IMAGE |
| `Save Image` | `SaveImage` | 1 | `images`（IMAGE）、`filename_prefix`（STRING） | IMAGE（原样返回）+ UI 结果 |

9 条连线的类型必须如下，缺一条、多一条或接错目标都不通过：

| # | 上游输出（类型） | 下游输入 |
|---|---|---|
| 1 | `Load Checkpoint.MODEL`（MODEL） | `KSampler.model` |
| 2 | `Load Checkpoint.CLIP`（CLIP） | 正向 `CLIP Text Encode.clip` |
| 3 | `Load Checkpoint.CLIP`（CLIP） | 负向 `CLIP Text Encode.clip` |
| 4 | 正向 `CLIP Text Encode.CONDITIONING`（CONDITIONING） | `KSampler.positive` |
| 5 | 负向 `CLIP Text Encode.CONDITIONING`（CONDITIONING） | `KSampler.negative` |
| 6 | `Empty Latent Image.LATENT`（LATENT） | `KSampler.latent_image` |
| 7 | `KSampler.LATENT`（LATENT） | `VAE Decode.samples` |
| 8 | `Load Checkpoint.VAE`（VAE） | `VAE Decode.vae` |
| 9 | `VAE Decode.IMAGE`（IMAGE） | `Save Image.images` |

### 基线参数

所有对照实验都以这条基线为准。模型或提示词可以按你的本地环境替换，但必须在表格与 `reflection.md` 中写明，且整组实验保持一致。

| 项 | 基线值 | 说明 |
|---|---|---|
| checkpoint | `v1-5-pruned-emaonly-fp16.safetensors` | 放在 `models/checkpoints`；换模型需记录实际文件名 |
| 正向提示词（`P1`） | `beautiful scenery nature glass bottle landscape, purple galaxy bottle` | 整组实验固定，不改写 |
| 负向提示词（`P1-neg`） | `text, watermark` | 整组实验固定 |
| `width` × `height` | 512 × 512 | 8 的倍数；SD1.5 原生尺寸 |
| `batch_size` | 1 | 实验阶段不并行多张 |
| `seed` | 12345 | 必须写进表格；API 提交时它是固定值 |
| `control_after_generate` | `Keep` | 否则每次 Run 都会换种子，污染对照 |
| `steps` | 20 | 步数实验的基线 |
| `cfg` | 8.0 | CFG 实验的基线 |
| `sampler_name` | `euler` | 采样器实验的基线 |
| `scheduler` | `normal` | 调度器实验的基线 |
| `denoise` | 1.0 | 文生图完整去噪 |
| `filename_prefix` | `practice-a/txt2img` | 输出落到 `output/practice-a/`，再复制到 `practice-a/outputs/`（未在本机实测，理论预期行为） |

### 单变量实验要求

- 提交 **1 条基线 + 4–6 组单变量变体**，也就是实验表共 5–7 行。
- 必须至少覆盖 **CFG** 与 **steps** 两个变量；其余从 `seed`、尺寸（`width`/`height`）、`sampler_name`、`scheduler` 中选择。尺寸变化会同时改潜变量形状，记录为“尺寸变体”即可。
- 每一行只允许一个字段与基线不同。不要在第一行变体的基础上再改第二个字段；每行都直接和基线比。
- 建议每个变量至少取两个非基线值（例如 CFG 4 与 12、steps 10 与 40），但这些算多组，总数仍控制在 6 组以内。
- 记录耗时（可用秒表或界面显示，注明测量方式），并写下与基线相比的具体可见差异，避免“更好/更差”这类无指向判断。
- 所有运行保持同一个 checkpoint、同一组提示词、`batch_size = 1`、`denoise = 1.0`。

## 4–5 步实现提示

1. **先搭骨架（约 15 分钟）**：从 Menu → New 打开空白画布。先放 `Load Checkpoint` 与 `KSampler`，连好 MODEL；再用 `N` 或右键菜单补齐两个 `CLIP Text Encode`、`Empty Latent Image`、`VAE Decode`、`Save Image`。不要一边搭一边调参数。
2. **数线与标类型**：对照 9 条线逐条检查，给正向/负向节点改标题或加 Frame。打开 `node_types.md`，按节点逐个抄下输入/输出槽类型与 widget 类型，不靠记忆。
3. **跑基线并固定证据**：把 `seed` 设为 12345，确认 `control_after_generate = Keep`，按 `Ctrl + Enter` 运行。记录耗时、输出文件名，把 PNG 复制到 `practice-a/outputs/`，保存 `workflow.json`。
4. **做 4–6 组单变量实验**：每次只改一个字段，改完立即在 CSV 行记录全部参数与观察；每跑完一组，恢复该字段到基线再改下一个。优先做 CFG（4、12）与 steps（10、40），再选 seed 或尺寸。
5. **冲刺验收**：按下方“验收标准与测试用例”逐项检查；做至少 3 个非法/边界测试并把实际提示写进 `reflection.md`；拍画布截图，用校验脚本检查 JSON 后打包。

## 验收标准与测试用例

### 结构验收

| 编号 | 检查项 | 通过标准 |
|---|---|---|
| S1 | JSON 语法 | `python3 -m json.tool practice-a/workflow.json` 退出码为 0 |
| S2 | 节点与连线计数 | 校验脚本输出 `PASS`；`nodes` 为 7、`links` 为 9 |
| S3 | 节点类型 | `CheckpointLoaderSimple` 1、`CLIPTextEncode` 2、`EmptyLatentImage` 1、`KSampler` 1、`VAEDecode` 1、`SaveImage` 1 |
| S4 | 类型标注 | `node_types.md` 覆盖全部 7 个节点，每个端口都写类型；widget 与 input slot 分开标注 |
| S5 | 基线可运行 | 无 Required input missing、无缺失模型；`Save Image` 出现结果，`outputs/` 中有对应 PNG（以你机器实际运行为准） |
| S6 | 截图 | `screenshot_canvas.png` 能一次看清 7 节点、9 连线与关键参数；无红色错误边框 |
| S7 | 实验表 | 1 条基线 + 4–6 组变体；逐行检查只有一个字段偏离基线；`control_after_generate` 全为 `Keep` |
| S8 | 可复现性 | 输出文件存在且与 CSV 的 `output_file` 一致；`reflection.md` 写清模型、提示词 ID、结论与一次失败测试 |

### 验收校验脚本（本机可运行，不依赖 ComfyUI）

把下面代码保存为 `check_workflow.py`，用 `practice-a/workflow.json` 作为参数运行。它只检查 UI Workflow JSON 的节点/连线数量与节点类型：

```python
import json, sys
from collections import Counter

REQUIRED = {
    "CheckpointLoaderSimple": 1, "CLIPTextEncode": 2, "EmptyLatentImage": 1,
    "KSampler": 1, "VAEDecode": 1, "SaveImage": 1,
}

def check(path):
    data = json.load(open(path, encoding="utf-8"))
    nodes, links = data.get("nodes", []), data.get("links", [])
    counts = Counter(n.get("type") for n in nodes)
    errors = []
    if len(nodes) != 7:
        errors.append(f"nodes={len(nodes)}, expected 7")
    if len(links) != 9:
        errors.append(f"links={len(links)}, expected 9")
    for node_type, want in REQUIRED.items():
        if counts.get(node_type, 0) != want:
            errors.append(f"{node_type}: {counts.get(node_type, 0)}, expected {want}")
    return errors

errors = check(sys.argv[1])
print("PASS" if not errors else "FAIL: " + "; ".join(errors))
```

本机已用合成的 UI JSON（不是 ComfyUI 生成）验证过两种结果：7 节点 9 连线时输出 `PASS`；删掉 `Save Image` 与一条线时输出：

```text
$ python3 check_workflow.py broken.json
FAIL: nodes=6, expected 7; links=8, expected 9; SaveImage: 0, expected 1
```

### 实验表校验脚本（检查单变量与输出文件）

把下面的脚本保存为 `check_experiments.py`，第一个参数是 `experiment_table.csv`，第二个参数是存放 PNG 的目录（例如 `practice-a/outputs`）。它会检查：基线恰好 1 行、变体 4–6 行、`control_after_generate` 全为 `Keep`、每行只改一个变量（`size` 允许改 `width`/`height` 中的任意非空子集）、以及输出文件存在。

```python
import csv, sys
from pathlib import Path

FIELDS = ["model", "prompt_id", "width", "height", "batch_size", "seed",
          "control_after_generate", "steps", "cfg", "sampler", "scheduler", "denoise"]
VAR_FIELDS = {"cfg": {"cfg"}, "steps": {"steps"}, "seed": {"seed"},
              "sampler": {"sampler"}, "scheduler": {"scheduler"},
              "size": {"width", "height"}}

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
out_dir = Path(sys.argv[2])
baselines = [r for r in rows if r["role"] == "baseline"]
variants = [r for r in rows if r["role"] == "variant"]
errors = []
if len(baselines) != 1:
    errors.append(f"baseline rows={len(baselines)}, expected 1")
if not 4 <= len(variants) <= 6:
    errors.append(f"variant rows={len(variants)}, expected 4-6")
if baselines:
    base = baselines[0]
    for r in rows:
        if r["control_after_generate"] != "Keep":
            errors.append(f"{r['run_id']}: control_after_generate={r['control_after_generate']}, expected Keep")
        if r is not base:
            expected = VAR_FIELDS.get(r["changed_variable"])
            if expected is None:
                errors.append(f"{r['run_id']}: unknown changed_variable={r['changed_variable']}")
                continue
            changed = {f for f in FIELDS if r[f] != base[f]}
            ok = (bool(changed) and changed <= expected) if r["changed_variable"] == "size" else changed == expected
            if not ok:
                errors.append(f"{r['run_id']}: changed {sorted(changed)}, expected only {sorted(expected)}")
        if not (out_dir / Path(r["output_file"]).name).exists():
            errors.append(f"{r['run_id']}: missing output {r['output_file']}")
print("PASS" if not errors else "FAIL: " + "; ".join(errors))
```

本机用合成的 CSV 与 7 个占位文件（都不是 ComfyUI 产物）测试过：按隐藏参考模板填写时输出 `PASS`；故意把 R5 的 `cfg` 也改成 `9.0` 时输出：

```text
$ python3 check_experiments.py practice-a/experiment_table.csv practice-a/outputs
PASS
$ python3 check_experiments.py experiment_bad.csv outputs
FAIL: R5: changed ['cfg', 'seed'], expected only ['seed']
```

### 边界与非法输入测试

至少做下面 3 项，并把**你机器上的实际提示与处理**写进 `reflection.md`。以下预期均“未在本机实测，理论预期行为”：

| 编号 | 非法/边界输入 | 预期行为 | 你要记录什么 |
|---|---|---|---|
| B1 | 断开 `Empty Latent Image.LATENT → KSampler.latent_image` 后点 Run | 提示 `KSampler is missing a required input: latent_image` | 实际报错文本；补线后是否恢复 |
| B2 | 断开负向 `CONDITIONING → KSampler.negative` | 提示缺少 `negative` 必填输入 | 实际报错是否点名 `negative` |
| B3 | 尝试把 `Load Checkpoint.VAE`（VAE）拖到 `KSampler.model`（MODEL） | 界面拒绝建立连线，不出现新 link | 界面反馈（是否静默拒绝/高亮不兼容） |
| B4 | 在副本中把 `width` 设为 513 或非法 JSON 字段 | 界面按步长 8 限制；手改 JSON 的非常规值不应作为有效基线 | 你如何确认 `width/height` 都是 8 的倍数 |
| B5 | 正负提示词节点接反，或同一个 `CONDITIONING` 同时接 `positive` 与 `negative` | 能运行，但输出偏离提示词或 CFG 不再产生引导差异 | 固定 seed 下与基线的可见差异 |

做完非法测试后恢复正确的 `workflow.json`，不要把故意断线的版本当成最终交付。

## 如何读你的实验结果

实验表不是流水账。每一行至少回答三个问题：**改了什么**、**看到了什么具体差异**、**付出了什么代价**。建议用同一组观察维度，避免只写“更好”：

| 观察维度 | 可以怎么写 | 不能怎么写 |
|---|---|---|
| 提示词贴合 | “瓶子轮廓仍在；画面里出现文字/水印元素” | “效果不错” |
| 构图与主体 | “主体位置从居中变为偏左，背景层次减少” | “更好看” |
| 画质与伪影 | “边缘出现高对比色边；暗部细节减少” | “有点崩” |
| 耗时与显存 | “耗时约增加一倍；未 OOM” | “变慢了” |

几个变量的读法：

- **CFG**：对比基线 8 与变体 4、12，观察贴合度、饱和度、对比与伪影。结论要限定在“同 seed、同模型、同提示词”下；不要说“CFG 12 永远更好”。
- **steps**：对比 10、20、40，同时记录耗时；如果 40 相对 20 的可见差异很小，结论应是“对当前模型与 sampler，平台期出现在 20 附近”，而不是“步数无用”。
- **seed**：换 seed 会换初始噪声，构图和细节整体改变。它适合回答“同一配置下样本多样性如何”，不能用来判断 CFG 或 steps 的效果。
- **尺寸**：512×768 同时改变潜变量形状与画幅，构图、主体占比和耗时都会变；不要用不同画幅的图直接比较“清晰度绝对分数”，先确认内容仍符合提示词。
- **sampler / scheduler**：一次只换其中一个，并记录名称。不同采样器每步开销不同，耗时差异不能只按 steps 推算。

常见无效结论与改写：

| 无效结论 | 为什么无效 | 可验证的改写 |
|---|---|---|
| “CFG 12 更好” | 没有对照标准与固定变量 | “固定 seed 12345 下，CFG 12 比基线 8 更饱和，边缘色偏增加” |
| “40 步明显更精细” | 没有记录耗时，也没有盲看 | “40 步耗时增加约 X 倍；与 20 步相比，在 Y 细节上差异可见/不可见” |
| “换 seed 后画质下降” | seed 改变的是构图与噪声，不是画质旋钮 | “seed 12346 的主体位置与背景布局不同于基线” |
| “这个采样器更快” | 只测了一次且未固定其他变量 | “同一 seed/scheduler/steps 下，X 采样器平均耗时较低，画面差异为……” |

## 卡点提示

1. **找不到节点**：按 `N` 打开 Node Library，切到 `All nodes`，直接搜类名或界面名；例如搜 `KSampler`、`VAE Decode`。右键 `Add Node` 的分类路径是 `model > loaders`、`model > conditioning`、`model > latent`、`model > sampling`、`image`。
2. **线拖不到输入槽上**：先看两个端点颜色和类型是否相同。`MODEL` 只接 `model`，`CONDITIONING` 只接 `positive/negative`，`LATENT` 只接 `latent_image/samples`，`IMAGE` 只接 `images`；跨类型会被界面拒绝。
3. **点 Run 报 `Required input missing`**：报错会指出节点和输入名。检查 `KSampler` 的四个必填输入 `model`、`positive`、`negative`、`latent_image` 是否都接了线；再看 `VAE Decode` 的 `samples`、`vae` 是否齐全。
4. **模型下拉框找不到文件**：确认 `v1-5-pruned-emaonly-fp16.safetensors` 在 ComfyUI 实际读取的 `checkpoints` 目录（Desktop 看 Storage 的共享模型目录），按 `R` 刷新；若仍看不到，打开右侧 Issues 看 Missing Models 指向的目录。
5. **每组实验看起来都随机变化，CFG 结论不可信**：检查 `seed` 是否固定、`control_after_generate` 是否设成 `Keep`。如果每行 seed 不同，你就在比较噪声而不是参数。

## 隐藏参考解答

<details><summary>完整参考解答</summary>

### 完整节点链

```text
Load Checkpoint (MODEL, CLIP, VAE)
  ├─ MODEL ───────────────────────────────▶ KSampler.model
  ├─ CLIP ──▶ 正向 CLIP Text Encode (CONDITIONING) ─▶ KSampler.positive
  ├─ CLIP ──▶ 负向 CLIP Text Encode (CONDITIONING) ─▶ KSampler.negative
  ├─ VAE ──────────────────────────────────▶ VAE Decode.vae
  └─ Empty Latent Image (LATENT) ──────────▶ KSampler.latent_image
                                                │
                                                ▼ LATENT
                                           VAE Decode.samples
                                                │
                                                ▼ IMAGE
                                           Save Image.images
```

### 9 条连线与类型核对表

| 编号 | 源节点.输出（类型） | 目标节点.输入（类型） |
|---|---|---|
| 1 | Load Checkpoint.MODEL（MODEL） | KSampler.model（MODEL） |
| 2 | Load Checkpoint.CLIP（CLIP） | 正向 CLIP Text Encode.clip（CLIP） |
| 3 | Load Checkpoint.CLIP（CLIP） | 负向 CLIP Text Encode.clip（CLIP） |
| 4 | 正向 CLIP Text Encode.CONDITIONING（CONDITIONING） | KSampler.positive（CONDITIONING） |
| 5 | 负向 CLIP Text Encode.CONDITIONING（CONDITIONING） | KSampler.negative（CONDITIONING） |
| 6 | Empty Latent Image.LATENT（LATENT） | KSampler.latent_image（LATENT） |
| 7 | KSampler.LATENT（LATENT） | VAE Decode.samples（LATENT） |
| 8 | Load Checkpoint.VAE（VAE） | VAE Decode.vae（VAE） |
| 9 | VAE Decode.IMAGE（IMAGE） | Save Image.images（IMAGE） |

### 节点类型标注（`node_types.md` 参考）

| 节点 | 输入槽（类型） | widget（类型） | 输出槽（类型） |
|---|---|---|---|
| Load Checkpoint | 无 | `ckpt_name`（COMBO） | `MODEL`（MODEL）、`CLIP`（CLIP）、`VAE`（VAE） |
| CLIP Text Encode (Prompt) | `clip`（CLIP） | `text`（STRING，多行） | `CONDITIONING`（CONDITIONING） |
| Empty Latent Image | 无 | `width`（INT）、`height`（INT）、`batch_size`（INT） | `LATENT`（LATENT） |
| KSampler | `model`（MODEL）、`positive`（CONDITIONING）、`negative`（CONDITIONING）、`latent_image`（LATENT） | `seed`（INT）、`control_after_generate`（UI 选项）、`steps`（INT）、`cfg`（FLOAT）、`sampler_name`（COMBO）、`scheduler`（COMBO）、`denoise`（FLOAT） | `LATENT`（LATENT） |
| VAE Decode | `samples`（LATENT）、`vae`（VAE） | 无 | `IMAGE`（IMAGE） |
| Save Image | `images`（IMAGE）；隐藏输入 `prompt`、`extra_pnginfo` | `filename_prefix`（STRING） | `images`（IMAGE）；UI 结果 `ui`（UI_RESULT） |

### 基线参数表

| 参数 | 值 | 参数 | 值 |
|---|---|---|---|
| checkpoint | `v1-5-pruned-emaonly-fp16.safetensors` | `steps` | 20 |
| 正向提示词 | `beautiful scenery nature glass bottle landscape, purple galaxy bottle` | `cfg` | 8.0 |
| 负向提示词 | `text, watermark` | `sampler_name` | `euler` |
| `width` × `height` | 512 × 512 | `scheduler` | `normal` |
| `batch_size` | 1 | `denoise` | 1.0 |
| `seed` | 12345 | `control_after_generate` | `Keep` |

### 完整 API prompt 对照（不是必须提交的 `workflow.json`，用于核对节点与输入）

`workflow.json` 需要交 UI 格式；下面这份 API 格式可作为等价执行快照，用来核对你有没有漏输入或写错连线：

```json
{
  "3": {
    "class_type": "KSampler",
    "inputs": {
      "seed": 12345, "steps": 20, "cfg": 8.0,
      "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0,
      "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]
    }
  },
  "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "v1-5-pruned-emaonly-fp16.safetensors"}},
  "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
  "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "beautiful scenery nature glass bottle landscape, purple galaxy bottle", "clip": ["4", 1]}},
  "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "text, watermark", "clip": ["4", 1]}},
  "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
  "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "practice-a/txt2img", "images": ["8", 0]}}
}
```

### 对照实验模板（6 组变体 + 基线）

把下面内容保存为 `experiment_table.csv`，按你的实际运行填写 `time_s`、`output_file` 与 `observation`；`output_file` 写相对 `output/` 的文件名或以你实际前缀为准。预期观察方向只是理论预测（未在本机实测），不是标准答案。

```csv
run_id,role,changed_variable,changed_value,model,prompt_id,width,height,batch_size,seed,control_after_generate,steps,cfg,sampler,scheduler,denoise,output_file,time_s,observation
R0,baseline,none,none,v1-5-pruned-emaonly-fp16.safetensors,P1,512,512,1,12345,Keep,20,8.0,euler,normal,1.0,practice-a/txt2img_00001_.png,,待填写
R1,variant,cfg,4.0,v1-5-pruned-emaonly-fp16.safetensors,P1,512,512,1,12345,Keep,20,4.0,euler,normal,1.0,practice-a/txt2img_00002_.png,,待填写
R2,variant,cfg,12.0,v1-5-pruned-emaonly-fp16.safetensors,P1,512,512,1,12345,Keep,20,12.0,euler,normal,1.0,practice-a/txt2img_00003_.png,,待填写
R3,variant,steps,10,v1-5-pruned-emaonly-fp16.safetensors,P1,512,512,1,12345,Keep,10,8.0,euler,normal,1.0,practice-a/txt2img_00004_.png,,待填写
R4,variant,steps,40,v1-5-pruned-emaonly-fp16.safetensors,P1,512,512,1,12345,Keep,40,8.0,euler,normal,1.0,practice-a/txt2img_00005_.png,,待填写
R5,variant,seed,12346,v1-5-pruned-emaonly-fp16.safetensors,P1,512,512,1,12346,Keep,20,8.0,euler,normal,1.0,practice-a/txt2img_00006_.png,,待填写
R6,variant,size,512x768,v1-5-pruned-emaonly-fp16.safetensors,P1,512,768,1,12345,Keep,20,8.0,euler,normal,1.0,practice-a/txt2img_00007_.png,,待填写
```

预期观察方向（理论预测，未在本机实测）：CFG 4 可能比基线更自由但更不贴合提示词；CFG 12 可能出现过饱和/伪影；steps 10 细节可能偏少；steps 40 相对 20 的差异可能很小且耗时上升；换 seed 会改变构图；512×768 变为竖幅构图。

### 排错表

| 症状 | 可能原因 | 先检查什么 | 处理 |
|---|---|---|---|
| `... is missing` | 模型不在 `checkpoints` 目录或已改名 | 右侧 Issues → Missing Models 中的目录提示 | 放回正确目录，按 `R` 刷新 |
| `KSampler is missing a required input: latent_image` | 缺第 6 条线 | `KSampler.latent_image` 是否为空 | 接 `Empty Latent Image.LATENT` |
| `KSampler is missing a required input: negative` | 负向节点未接或接了别的类型 | `KSampler.negative` 与负向节点输出 | 接负向 `CONDITIONING` |
| 线拖不上 | 源/目标类型不同 | 两端颜色与类型 | 只连同类型端口 |
| 画面与提示词相反/负向词出现 | 正负节点接反，或同一节点接两端 | 两条 `CONDITIONING` 线的源节点 | 交换连接；正负各用独立节点 |
| 每组实验差异不可解释 | `control_after_generate` 不是 Keep，seed 在变 | 实验表 seed 列与界面设置 | 设 Keep，固定 seed 重跑 |
| 找不到生成文件 | 前缀含子目录，或看错输出位置 | `Save Image.filename_prefix` 与 Assets | 去 `output/` 对应子目录查找，文件名按计数器递增 |

</details>

## 加分挑战

1. **导出 API prompt 并做差异分析**：用 `File → Export (API)` 导出当前工作流，与隐藏参考里的 API JSON 对比。写出哪些字段相同、哪些 UI 信息被删掉，以及为什么 API 格式在界面打开没有节点布局（Ch 24 会展开服务端提交）。
2. **命名与元数据**：把 `filename_prefix` 改成带子目录与 `%date:yyyy-MM-dd%` 的形式，再生成一张；用 Ch 02 的 Python 脚本检查 PNG 的 `workflow`/`prompt` 元数据，并验证把 PNG 拖回画布能恢复工作流（界面行为未在本机实测，理论预期行为；记录你的实际结果）。
3. **采样器单变量**：保持 `scheduler = normal` 与其余基线不变，仅把 `sampler_name` 改为 `dpmpp_2m`（名称来自 v0.49.0 源码核对），记录耗时与观感差异，并说明为什么不能只凭名字判断“更高级”。
4. **画布组织**：把一个 Frame 放在整张工作流外，给 Frame 命名 `Practice A - SD1.5 txt2img`，确认 Frame 不增加 `nodes` 数量（`nodes` 仍为 7），截图检查整组节点都在 Frame 内且无遮挡。

## 评分表与自检

### 评分表（满分 100，加分另计最多 10）

| 维度 | 分值 | 满分标准 |
|---|---|---|
| 结构与连线 | 20 | 7 节点、9 连线、类型全部正确；无额外节点；JSON 校验 PASS |
| 类型标注 | 15 | `node_types.md` 覆盖每个输入/输出槽与 widget，类型无遗漏；区分 widget 与 input slot |
| 基线运行与输出 | 15 | 基线参数完整；可运行；PNG 在 `outputs/`；seed 固定、`control_after_generate = Keep` |
| 单变量实验 | 25 | 4–6 组变体，每行只改一个字段；覆盖 CFG 与 steps；记录耗时与具体观察 |
| 证据与可复现性 | 15 | `workflow.json`、截图、CSV、输出文件一致；模型、提示词、参数、版本齐全 |
| 反思与自检 | 10 | 至少 3 项非法/边界测试有实际记录；结论有证据；提出下一轮假设 |
| 加分挑战 | +10 | 任选最多两项，每项 5 分；记录证据与解释 |

### 自检清单

- [ ] 不看 Ch 03 与隐藏参考，能复述 7 个节点的顺序和 9 条线分别连接哪里吗？
- [ ] 能在 `node_types.md` 中把 MODEL、CLIP、VAE、CONDITIONING、LATENT、IMAGE 六类端口与节点一一对应吗？
- [ ] 实验表里每一行都能指出“相对基线只改了哪一个字段”吗？有没有行悄悄改了 seed 或尺寸？
- [ ] 你知道为什么 `KSampler` 不能直接接 `Save Image`，而必须经过 `VAE Decode` 吗？
- [ ] 你能说出 512×512 在潜空间里为什么是 64×64、元素数是 16,384 吗？
- [ ] B1–B5 至少 3 项测试，你记录了实际报错或界面行为，而不是只写“理论上会报错”吗？
- [ ] `workflow.json` 通过了 `python3 -m json.tool` 与 `check_workflow.py` 吗？
- [ ] 你的 `reflection.md` 是否写下了模型文件名、提示词 ID、一次失败测试的结论与下一次要验证的假设？

## 完成之后

完成本练习并通过自检后，你已经拥有第一条可复现的基线工作流。下一章会拆开 checkpoint 里打包的三样东西，比较 Checkpoint、拆分式 UNET/CLIP/VAE 加载器、精度格式与 8GB 显存下的选型取舍。

→ [Ch 05 模型全景与选型：Checkpoint、拆分模型、精度与 8GB 取舍](./05-models-and-selection.md)
