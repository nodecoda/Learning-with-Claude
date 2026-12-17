# Ch 06 提示词与条件：CLIP、正负条件、权重语法与单变量实验

> **目标**：理解 `CLIPTextEncode` 如何把文字变成扩散模型可用的 `CONDITIONING`，分清正向与负向条件在不同模型家族里的作用，掌握官方文档定义的 ComfyUI 提示词语法（权重、转义、embedding、动态提示与注释），会用条件组合节点，并能用单变量实验判断一次提示词修改是否真的有效。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15 发布）与 docs.comfy.org 在 2026-12-17 的页面为基线。编写环境没有可用的 NVIDIA 驱动，也没有安装 ComfyUI；凡涉及 ComfyUI 实际编码结果与生成效果的内容都标注为“未在本机实测，理论预期行为”。文中的纯 Python/Node 片段只验证分词与注释规则，不代表完整模型推理。

## 为什么需要这个？

Ch 03–04 里你把提示词敲进 `CLIPTextEncode`，调步数、CFG 和采样器，图就出来了。很多人停在这里，把提示词当成“玄学咒语”：堆质量词、照抄别人的权重括号、加一长串 negative prompt，却不知道哪一句起了作用、哪一句被 tokenizer 吃掉了、哪一句在 CFG=1 时根本没有参与计算。

ComfyUI 把文本编码单独做成一个节点，是有原因的。在 WebUI 时代，提示词、权重解析、正负条件、采样参数都在一个大表单里，改坏一个括号很难定位是哪一层的问题。ComfyUI 的 `CLIPTextEncode` 输出不是字符串，而是一个带元数据的 `CONDITIONING` 数据结构；下游的 `KSampler` 在每个去噪步都会读取它。把文本与条件解耦以后，你可以：

- 用两个甚至更多 `CLIPTextEncode` 编码不同部分，再用条件节点组合；
- 把条件限定到画面某个区域或某个时间步范围；
- 排查“是提示词没表达清楚，还是编码器/模型没接住”；
- 用固定种子做单变量实验，把“感觉变好了”变成可复现的记录。

历史背景也值得知道。SD1.5 时代，社区发明了 `(word:1.2)` 这类权重语法和 `embedding:EasyNegative` 这种文本嵌入用法；ComfyUI 保留了它们并写进官方内置节点文档。到了 Flux、Qwen-Image、Z-Image 这些 DiT 家族，文本编码器从 CLIP-L 换成了 T5XXL、Qwen-VL、Qwen3、Mistral 等大模型，上下文长度、语言能力和权重语法支持都不一样。**同一套提示词写法不能无条件跨家族迁移**，这是本章最需要建立的边界感。

## 先建立直觉

把一次条件编码想成“把一句话压成一张给扩散模型看的说明书”：

```
提示词字符串（正面） ─▶ CLIPTextEncode ─┐
                                         ├─▶ CONDITIONING（正） ─┐
提示词字符串（负面） ─▶ CLIPTextEncode ─┘                        ├─▶ KSampler ──▶ LATENT
CLIP / T5 / Qwen-VL（来自 Load Checkpoint 或 Load CLIP） ──────┘
```

`CONDITIONING` 在 ComfyUI 里不是纯文本，而是一个**列表**：每个元素大致是 `[张量, 字典]`。张量通常是 `[batch, tokens, channels]` 的文本嵌入；字典里放 `pooled_output`、区域 `area`、掩码 `mask`、时间步范围等额外信息。不同模型家族看的是不同字段：

- SD1.5 / SDXL：主要看 CLIP 的 token 嵌入，SDXL 还会用 pooled text embedding；
- Flux：`DualCLIPLoader` 同时加载 CLIP-L 与 T5XXL，两个编码器的结果被合并进条件；
- Qwen-Image：文本编码器是 Qwen2.5-VL 7B，中文、英文与长上下文能力来自它；
- Z-Image：模板用 `CLIPLoader` 的 `lumina2` 类型加载 Qwen3-4B 文本编码器；
- Flux.2：文本编码器是 Mistral 3 Small；Flux 3 Klein：Qwen3-VL-4B，`CLIPLoader` 类型 `flux3`。

**正向条件**告诉模型“要出现什么”，**负向条件**告诉模型“作为对比，不希望出现什么”。在标准 CFG（Classifier-Free Guidance）里，采样器每步会同时估计“有条件”和“无条件/负向”两个噪声预测，再按 CFG 强度外推：

```
预测 = 负向预测 + (正向预测 - 负向预测) × CFG
```

所以负向提示词不是从正向提示词里做字符减法，而是给 CFG 提供一个参照方向。这个公式来自 v0.49 `comfy/samplers.py` 的 `cfg_function`，Ch 04 已经介绍过 CFG 的直觉；本章要补充一个关键事实：**当 CFG=1.0 时，v0.49 的采样路径会跳过无条件分支**（`sampling_function` 中 `uncond_ = None`，除非显式关闭该优化），此时负向提示词基本不参与计算。Flux.1 官方教程也直接说明“不需要负向提示词”。换模型后先看官方模板的 CFG/guidance 与负向条件接法，不要原样套用 SD1.5 的 negative 词库。

## `CLIPTextEncode`：输入、输出与失败条件

官方内置节点页给出的输入输出很简洁：

| 项目 | 名称 | 类型 | 说明 |
|---|---|---|---|
| 输入 | `text` | `STRING` | 多行文本，支持动态提示（dynamic prompts） |
| 输入 | `clip` | `CLIP` | 由 `Load Checkpoint` 或 `Load CLIP` / `DualCLIPLoader` 提供 |
| 输出 | `CONDITIONING` | `CONDITIONING` | 文本嵌入与元数据，接给 `KSampler` 的 positive/negative 或条件组合节点 |

v0.49 源码里这个节点的核心只有两步：`tokens = clip.tokenize(text)`，然后 `clip.encode_from_tokens_scheduled(tokens)`。它在两种情况下会直接失败：

- `clip` 输入为 `None`：例如 checkpoint 不含有效 CLIP，源码抛出 `ERROR: clip input is invalid: None`，并提示检查 checkpoint 是否包含文本编码器。
- 文本编码器架构与加载时声明的 `type` 不匹配：通常在加载或编码阶段报维度/权重错误。Ch 05 已经讲过 `CLIPLoader` 的 `type` 必须与模型家族配套。

## 文本编码器差异：CLIP、T5、Qwen-VL、Mistral

“token 上限”不是所有模型共用的一个数字。ComfyUI v0.49 的源码里，不同编码器的分词器配置不同；下面这些值来自源码，而不是推测：

| 编码器（常见家族） | v0.49 分词器关键设置 | 直观后果 |
|---|---|---|
| CLIP-L / CLIP-G（SD1.5、SDXL、Flux 的 CLIP 分支） | `SDTokenizer` 默认 `max_length=77`，带 start/end token，`pad_to_max_length=True` | 每个批次最多 77 个 token；超过后会**切成多个 77 token 批次**，不是简单丢弃尾部 |
| T5XXL（Flux.1/SD3 等） | Flux 的 `T5XXLTokenizer`：`max_length=99999999`、`min_length=256`、`pad_with_end=False`、`pad_to_max_length=False` | 没有 77 的硬上限，最短补到 256 token；长提示可用，但注意力与显存成本随 token 数上升 |
| Qwen2.5-VL 7B（Qwen-Image） | `max_length=99999999`、`min_length=1`；源码还会自动套一层聊天模板，把用户文本包装成“描述图像颜色、形状、材质、空间关系”的 system + user 消息 | 原生支持中文与长提示；你写的提示词进入的是 Qwen-VL 的对话格式，不是 CLIP 的标签格式 |
| Qwen3-4B（Z-Image 模板） | `min_length=512`、`max_length=99999999` | 模板会把文本补到至少 512 token；短提示也会占据一段固定序列长度 |
| Mistral 3 Small（Flux.2） | v0.49 的 Mistral3 tokenizer 构造时设置 `disable_weights=True` | 在该编码器上，括号权重语法不会生效；提示词结构比权重括号更重要 |

这张表解释了三个常见困惑：

1. **“为什么我写了 100 个词，SD1.5 后面像没写？”** 因为 CLIP 的 77 token 窗口被切成多段，每段单独带 start/end 与 padding；尾部语义进入后段后，和前面的主体描述不在同一段上下文里，权重自然变弱。关键主体、风格、构图尽量放在前 77 token 内。
2. **“Flux 是不是可以无限长？”** 技术上 T5 分词器没有 77 硬上限，但 token 越多，自注意力计算与显存越高，而且提示词长度超过训练分布后遵循度未必线性提升。把长提示写成结构化短句，比堆砌同义词更可控。
3. **“为什么 Qwen-Image 的中文比 SD1.5 好？”** 不是括号语法不同，而是文本编码器本身是 Qwen2.5-VL 7B，官方教程明确强调多语言文字渲染能力；SD1.5 的官方 Text to Image 教程则建议尽量用英文、用逗号分隔短语。语言能力属于编码器与训练数据，不属于 `CLIPTextEncode` 节点。

## 官方提示词语法：权重、转义、embedding、动态提示与注释

以下语法来自 docs.comfy.org 的 `ClipTextEncode` 内置节点页与 ComfyUI 前端源码；旧教程里没有写进官方文档的写法，不要当作标准。

### 权重与括号

官方节点文档：

- `(beautiful:1.2)`：提高 `beautiful` 的权重。
- `(beautiful:0.8)`：降低权重。
- 裸括号 `(beautiful)`：默认按 `1.1` 处理。
- 想在提示词里保留字面括号，用反斜杠转义：`\(word\)`。
- 在节点文本框里可以用 `Ctrl + 上/下方向键` 快速调权重，步长在设置里可改。

### 我实际跑过的权重解析

为了确认嵌套括号到底怎么算，我把 v0.49 `comfy/sd1_clip.py` 里不依赖 torch 的 `parse_parentheses` 与 `token_weights` 原样抄到本机 Python 运行。下面是真实输出（不是 ComfyUI 生成输出）：

```python
def parse_parentheses(string):
    result = []
    current_item = ""
    nesting_level = 0
    for char in string:
        if char == "(":
            if nesting_level == 0:
                if current_item:
                    result.append(current_item)
                    current_item = "("
                else:
                    current_item = "("
            else:
                current_item += char
            nesting_level += 1
        elif char == ")":
            nesting_level -= 1
            if nesting_level == 0:
                result.append(current_item + ")")
                current_item = ""
            else:
                current_item += char
        else:
            current_item += char
    if current_item:
        result.append(current_item)
    return result

def token_weights(string, current_weight):
    a = parse_parentheses(string)
    out = []
    for x in a:
        weight = current_weight
        if len(x) >= 2 and x[-1] == ')' and x[0] == '(':
            x = x[1:-1]
            xx = x.rfind(":")
            weight *= 1.1
            if xx > 0:
                try:
                    weight = float(x[xx+1:])
                    x = x[:xx]
                except:
                    pass
            out += token_weights(x, weight)
        else:
            out += [(x, current_weight)]
    return out

for s in ["cat", "(cat)", "(cat:1.2)", "a (cat:1.2) dog",
          "((cat))", "((cat:0.5))", "(a (cat:0.5):1.2)"]:
    print(repr(s), "->", token_weights(s, 1.0))
```

```text
'cat' -> [('cat', 1.0)]
'(cat)' -> [('cat', 1.1)]
'(cat:1.2)' -> [('cat', 1.2)]
'a (cat:1.2) dog' -> [('a ', 1.0), ('cat', 1.2), (' dog', 1.0)]
'((cat))' -> [('cat', 1.2100000000000002)]
'((cat:0.5))' -> [('cat', 0.5)]
'(a (cat:0.5):1.2)' -> [('a ', 1.2), ('cat', 0.5)]
```

两个结论和直觉不一样：

- 嵌套裸括号按 `1.1^n` 累乘：`((cat))` 是 1.21（浮点误差显示为 1.2100000000000002）。十层括号就是 `1.1^10 ≈ 2.5937`，不需要故意堆很多层。
- **显式权重会覆盖外层权重**，不是相乘：`((cat:0.5))` 得到 0.5；`(a (cat:0.5):1.2)` 里 `cat` 是 0.5，而 `a` 是 1.2。想给不同部分不同权重，就分别写括号，不要指望嵌套乘法。

再看权重在模型里怎么生效。v0.49 `sd1_clip.py` 的 `encode_token_weights` 不是把 embedding 乘以权重，而是相对“空 token 嵌入”做线性插值：

```
z_weighted = (z - z_empty) * weight + z_empty
```

`weight=1` 时保持原嵌入；`weight=0` 时退回空 token 嵌入（相当于把该 token 的语义抹掉）；`weight>1` 时放大它与空 token 的差异。这解释了为什么权重过大不是“更强调”，而是把条件向量推到训练分布之外，容易出现色彩过饱和、构图崩坏或文字变形。

### 转义

- `\(` 和 `\)`：字面括号，不参与权重解析。
- `\{` 和 `\}`：字面花括号，不触发动态提示（见下）。

### Embedding 模型

官方节点文档给出的用法：

1. 把 embedding 文件放进 `ComfyUI/models/embeddings`；
2. 在提示词里写 `embedding:model_name`；
3. 支持 `.safetensors`、`.pt`、`.bin`；
4. **必须与模型架构匹配**：文档明确举例，为 SD1.5 设计的 embedding 不能在 SDXL 上正确工作。

示例（来自官方文档的场景）：

```text
worst quality, embedding:EasyNegative, bad quality
```

文件名要与磁盘上一致；写错名字时，ComfyUI 在后端会记录 “embedding does not exist, ignoring” 的警告并继续运行，所以“没报错”不代表 embedding 生效了。

### 动态提示

`{}` 里的选项会在每次提交提示词时随机选一个：

```text
{day|night|morning} street market, cinematic lighting
```

每次 Queue 都会重新随机；想保留字面花括号就写 `\{word\}`。动态提示由前端在提交时展开，不是模型端行为。做单变量实验时不要用动态提示，否则每次运行随机源就多了一个。

### 注释：`//` 与 `/* */`

ComfyUI 仓库 README 在提示词语法一行列出了 `//` comments。v0.49 前端 `packages/shared-frontend-utils/src/formatUtil.ts` 的 `processDynamicPrompt` 在提交前用正则剥离 C 风格的行注释与块注释：

```js
str.replace(/\/\*[\s\S]*?\*\/|\/\/.*/g, '')
```

我用本机 Node v24 运行了同一条正则，验证会出现的副作用（真实输出）：

```text
输入: masterpiece, red dress // no blue\nraw photo
输出: "masterpiece, red dress \nraw photo"

输入: text http://example.com/a
输出: "text http:"
```

也就是说：`//` 会把该行后面的所有内容删掉，包括提示词里的 `http://` 这种字符串。提示词里不要放网址；需要注释时，把注释单独放一行，并注意它会增加少量换行。注释剥离发生在前端序列化阶段，后端 `CLIPTextEncode` 收到的是已经清理过的文本。

## 条件组合节点：Combine、Concat、Average 与空间/掩码条件

一个 `CLIPTextEncode` 只能产出一组条件；想把“主体”和“风格”分开编码，或把条件限制到某个区域，就要用条件节点。以下节点名以 v0.49 内置节点文档与 `nodes.py` 为准。

| UI 标题 | 内部类 | 关键输入 | 行为（按源码/文档） |
|---|---|---|---|
| Conditioning (Combine) | `ConditioningCombine` | `conditioning_1`, `conditioning_2` | 把两个条件列表按 Python 列表拼接（`conditioning_1 + conditioning_2`），两个条件都保留，可串联多个 |
| Conditioning (Concat) | `ConditioningConcat` | `conditioning_to`, `conditioning_from` | 把 `conditioning_from` 的 token 张量沿序列维拼到 `conditioning_to` 后面；`conditioning_from` 只取第一个 |
| Conditioning (Average) | `ConditioningAverage` | `conditioning_to`, `conditioning_from`, `conditioning_to_strength`（0–1，默认 1.0） | 按权重线性混合两组嵌入：`to × strength + from × (1 - strength)`；只取 `conditioning_from` 的第一个 |
| Conditioning (Set Area) | `ConditioningSetArea` | `width`, `height`, `x`, `y`（步长 8），`strength` | 给条件附加空间区域元数据，坐标与尺寸按 8 倍数换算成 latent 网格；用于区域提示 |
| Conditioning (Set Area Percentage) | `ConditioningSetAreaPercentage` | 0–1 的宽高与坐标、`strength` | 同上，用百分比表示，适配不同分辨率 |
| Conditioning (Set Mask) | `ConditioningSetMask` | `mask`, `strength`, `set_cond_area` | 用 `MASK` 限定条件作用区域；`set_cond_area` 可决定是否把区域边界收紧到掩码 |
| Conditioning Zero Out | `ConditioningZeroOut` | `conditioning` | 把条件置零；Flux.1、Z-Image-Turbo 等官方模板常用作负向输入 |
| Conditioning (Set Timestep Range) | `ConditioningSetTimestepRange` | `start`, `end` | 只在指定的采样进度范围内应用该条件 |

### Combine 与“写成一句话”的区别

官方文档把 `Conditioning (Combine)` 的用法写得很清楚：两种条件权重相等；把风格与主体分别用两个 `CLIPTextEncode` 编码再合并，可能比把它们塞进一句长提示更准确，因为文本编码器对每个短句的语义聚类不同。你可以把它理解成“两份分别写好的说明书一起交给采样器”，而不是“把两句话拼成一句再编码”。

适用场景：

- 主体提示 + 风格提示分开编码，各用一个权重括号控制自己的部分；
- 正向条件与区域条件合并（配合 Set Area）；
- 串联多个 Combine 逐级添加条件。

### Concat 与 Average 的差异

- **Concat** 拼的是 token 序列（源码 `torch.cat((t1, cond_from), 1)`）。它适合把一段额外的条件 token 接到已有条件后面。源码里如果 `conditioning_from` 含多于一个条件，会记录警告：`Warning: ConditioningConcat conditioning_from contains more than 1 cond, only the first one will actually be applied to conditioning_to.` 所以不要把 Combine 的结果直接塞给 Concat 的 `conditioning_from`。
- **Average** 做的是逐元素加权平均，并同时混合 `pooled_output`（SDXL 会用）。`conditioning_to_strength=1` 时结果是 `to`，`0` 时是 `from`，中间值做插值。它适合做风格强度渐变或提示词插值；两组条件长度不同时，源码会截断到较短长度并补零。

### 负向条件不是“越多越好”

不同家族的负向条件用法：

| 家族 | 官方模板/教程的常见接法 | 说明 |
|---|---|---|
| SD1.5 / SDXL | 正向 `CLIPTextEncode` + 负向 `CLIPTextEncode`，CFG 通常大于 1 | 负向词在 CFG 公式中作为参照；传统 negative 词库主要服务这类模型 |
| Flux.1 [dev] | 官方教程写明“不需要负向提示词”；模板用 `ConditioningZeroOut` 处理 negative | CFG/guidance 机制与 SD 不同；照搬 SD 的 negative 可能没有收益 |
| Qwen-Image / Z-Image 系列 | 模板在加速配置下常见 CFG=1、空/零负向条件 | CFG=1 时 v0.49 跳过无条件分支；负向条件是否有效，以你当前模板与配置为准 |
| Flux.2 / Flux 3 | 使用 guidance/蒸馏与结构化提示，模板通常没有 SD 式 negative 词 | 先跑官方模板，再决定要不要加负向条件 |

## 提示词结构化写法与单变量实验

### 一个可检查的结构

把提示词按“模型需要知道的维度”拆开，而不是按形容词堆叠：

```text
[主体] + [外观/服装/材质] + [动作/表情] + [环境/背景] + [光线/时间] + [镜头/构图] + [风格/媒介] + [质量/限制]
```

示例（SD1.5 风格，短语式）：

```text
portrait of a young mechanic, oil-stained denim jacket, standing in a rainy garage,
warm tungsten light from the left, medium shot, shallow depth of field,
35mm film photograph, muted teal and amber palette
```

这不是“万能公式”，而是一张检查表：如果你的图缺光线、缺景别或材质不对，先看对应维度有没有写，而不是先加 `masterpiece`。官方 SD1.5 教程把 `masterpiece, best quality, 4k` 列为常用质量词，但在新模型上是否有效，要用下面实验验证，不要默认继承。

### 单变量实验协议

一次只改一个变量，否则无法归因。固定项：

- 模型文件与精度、文本编码器（同一 checkpoint / 同一 `type`）；
- seed（用固定值，不用 randomize）；
- 分辨率、batch size；
- steps、CFG/guidance、sampler、scheduler、denoise；
- 若有 LoRA/ControlNet，保持强度与开关不变；
- 若有动态提示 `{a|b}`，先去掉。

一次只改一个变量：一个短语、一个权重值、一句负向词、一种条件组合节点、一种编码器结构。每个变体至少跑 2 个不同 seed，避免把“这次抽卡运气好”当成提示词有效。

实验记录模板（未在本机实测；把“实际观察”一栏留给你自己的运行结果）：

| 编号 | 固定条件 | 改变的变量 | 理论预期（未实测） | 实际观察 | 结论 |
|---|---|---|---|---|---|
| A | SD1.5，seed 42，20 步，CFG 7，euler/normal，512×512 | 基线：`a red ceramic vase on a wooden table` | 主体与材质明确 |  |  |
| B | 同 A | 末尾加 `(red:1.3)` | 红色更突出，但可能影响桌面颜色 |  |  |
| C | 同 A | 末尾加 `(red:3.0)` | 颜色过饱和、物体边缘/背景异常风险上升 |  |  |
| D | 同 A | 把基线与 `studio lighting` 用 `ConditioningCombine` 分开编码 | 光线更明确，主体描述不被稀释 |  |  |
| E | 同 A | 负向加 `blurry, low detail` | CFG>1 时细节可能更干净；CFG=1 时应几乎无变化 |  |  |

把“实际观察”写成可比较的短句（例如“花瓶更红，桌面也偏红；杯柄位置不变”），比写“更好看”有用。下一章进入图生图和局部重绘后，同一套协议会继续用于 denoise、mask 与放大参数。

## 失败案例

**案例 1：权重过大。** `(golden hour:5.0)` 或 `((((cat))))`。权重不是“越强调越好”：线性插值会把 token 嵌入推到远离训练分布的位置，常见结果是局部过曝、色彩烧灼、结构崩坏或画面里出现无关文字。修正：先把权重放回 1.0，按 0.9/1.1/1.2 小步试；需要更强的作用时，优先改提示词结构或增加相关描述，而不是把数字拉到 5。

**案例 2：提示词过长，主体被挤到后段。** SD1.5/SDXL 的 CLIP 每批 77 token，超过后拆成多批。你把最重要的主体写在 120 个词之后，它进入第二批，和前面的风格描述不再共享同一个 77 token 上下文，效果变弱。修正：把主体与核心风格写在前 77 token 内；删除同义堆叠；用 `ConditioningCombine` 把“主体”和“风格”分两份短提示编码。

**案例 3：语言与模型不匹配。** 给 SD1.5 写很长一段中文，再惊讶于模型不按描述出图。官方 SD1.5 教程明确建议尽量用英文、逗号分隔短语；Qwen-Image 官方教程强调中文/英文/多语言文字渲染；Z-Image 教程强调中英双语。修正：按模型能力选语言；多语言模型也建议先做中文/英文对照实验，确认语义是否真的被编码进去。

**案例 4：注释或网址截断提示词。** 在提示词里写 `cyberpunk street // neon signs`，`//` 之后全部被前端删掉；写 `logo text http://example.com`，实际送到后端的是 `logo text http:`。修正：不要用 `//` 做行内说明；网址不要写进提示词；需要注释就单独占一行并确认结果。

**案例 5：Concat 吃掉了多个条件。** 先用 `ConditioningCombine` 合并了“主体+风格”，再把结果接到 `ConditioningConcat` 的 `conditioning_from`，源码只取第一个条件并打印警告，第二部分没有进入拼接。修正：`conditioning_from` 只放单一来源；需要多个条件时，先把每个单独处理，再在合适的阶段合并。

**案例 6：在 CFG=1 / Flux 模板里迷信 negative 词。** SD1.5 的 `low quality, bad hands, extra fingers` 照搬到 Flux.1 或 cfg=1 的 Z-Image-Turbo 模板，运行后没有变化，甚至因为改了 cfg 反而破坏画面。修正：先确认该家族的 CFG/guidance 是否启用无条件分支；Flux.1 官方教程直接说不需要负向提示词；Qwen/Z-Image 模板用 `ConditioningZeroOut` 或空文本时，尊重模板接法。

## 底层机制：它是怎么运行的？

**1. 分词与权重解析。** `CLIPTextEncode.encode` 首先调用 `clip.tokenize(text)`。以 SDTokenizer 为例：先处理转义，再把文本切成带权重的片段（`token_weights`），把 `embedding:` 替换成预计算嵌入，最后把 token 切成若干批，每批最多 `max_length` 个 token（默认 77），补上 start/end 与 padding。权重不是独立张量，而是随 token 一起保存的 `(token_id, weight)` 对。

**2. 文本编码器前向。** 每个 token 先查表得到 embedding，再经过文本 Transformer。对于带权重的 token，`encode_token_weights` 先得到“空 token 嵌入”，然后按 `(z - z_empty) * weight + z_empty` 插值；这样 weight=0 等价于抹掉该 token 的语义，weight>1 放大其相对空嵌入的差异。CLIP 还输出 pooled embedding（SDXL 会用它）；T5、Qwen-VL、Mistral 等则是不同结构，但最终都转成条件张量与附加字段。

**3. 条件打包。** 编码结果被包装成 `CONDITIONING` 列表。条件节点不运行神经网络，它们只改数据结构：

- `ConditioningCombine` 做列表拼接，保留多个条件项；
- `ConditioningConcat` 对 token 维做 `torch.cat`，把两段条件串成更长的序列；
- `ConditioningAverage` 按强度混合张量与 pooled 字段；
- `ConditioningSetArea` / `SetAreaPercentage` 把 `area`、`strength` 写入条件字典；
- `ConditioningSetMask` 把 `mask` 与 `strength` 写入条件字典；
- `ConditioningZeroOut` 把条件张量清零，常用于给无 classifier-free 分支的模型占位。

**4. 采样时的条件注入。** `KSampler` 调用的采样器在每个去噪步把条件送进模型。文本 token 嵌入通过交叉注意力（cross-attention）影响噪声预测；SDXL 的 pooled embedding 还会进入额外的条件通道；Set Area/Set Mask 写入的区域与掩码元数据会被模型侧的注意力或条件处理逻辑读取。不同模型的实现细节不同，但“条件在每一步重复注入”这个事实是共同的。

**5. CFG 与负向条件。** v0.49 的 `sampling_function` 在 `cfg != 1.0` 时同时计算正向与负向预测，`cfg_function` 按 `uncond_pred + (cond_pred - uncond_pred) * cond_scale` 合成；`cfg == 1.0` 且未禁用优化时不再计算 `uncond`。这解释了三个现象：负向词为何在 SD1.5 上有效、为何在 CFG=1 模板上几乎无效、为何提高 CFG 会让画面更“贴提示词”但也更容易过饱和。Flux 的 guidance 是另一套条件引导机制，官方教程与模板使用 `FluxGuidance` 节点，而不是直接套用 CFG 直觉。

**6. 为什么条件节点比“改字符串”更有用。** 字符串一改，分词、batch 切分、padding 全变；条件节点让你保留已经编码好的文本张量，只改空间范围、权重混合或时间步范围。单变量实验能成立，靠的就是“尽量少动上游编码，只改一个条件环节”。

## 对比与取舍

| 方案 | 适合什么 | 代价/边界 |
|---|---|---|
| 一句完整提示词 | 简单场景、SD1.5 入门、快速试构图 | 长句会跨 CLIP 批次；语义混杂后难归因 |
| 结构化短语（主体/环境/光线/风格） | 大多数文生图与图生图 | 需要按模型语言与编码器调整长度 |
| 权重括号 `(word:1.2)` | 微调单个概念的重要性 | 过大破坏嵌入分布；不同编码器支持度不同（如 Mistral3 `disable_weights`） |
| `embedding:name` | 复用社区训练的负向/风格嵌入 | 必须与架构匹配；文件缺失会静默忽略 |
| `ConditioningCombine` | 主体/风格分开编码、叠加区域条件 | 条件项变多，排查时要逐个禁用 |
| `ConditioningConcat` | 在 token 序列后追加条件片段 | `conditioning_from` 只取第一个；序列变长增加计算 |
| `ConditioningAverage` | 提示词插值、风格强度渐变 | 两组条件长度不同会被截断/补零；不是“语义加权和” |
| `ConditioningSetArea` / `SetMask` | 区域提示、局部风格 | 区域按 8 倍网格对齐；模型是否支持区域条件需实测 |
| 提高 CFG / 加 negative | SD1.5/SDXL 上增强贴合度 | CFG 过高会过饱和；CFG=1/Flux 模板下负向可能不参与 |

## 踩雷集锦

1. **“括号越多，强调越强” → 裸括号按 1.1^n 累乘，显式权重会覆盖外层。**
   `((cat))` 是 1.21；`((cat:0.5))` 是 0.5；十层括号约 2.59。权重要小步调，单个概念从 1.1–1.2 开始实验。

2. **“CLIP 超过 77 token 就会被截断” → v0.49 会切成多个 77 token 批次。**
   不是丢掉尾部，而是尾部进入新批次、单独 padding；但它与前面的上下文断开，效果会衰减。把主体与关键风格前置。

3. **“Flux 也要写 negative prompt” → 先看官方模板与 CFG/guidance 机制。**
   Flux.1 官方教程明确说不需要负向提示词；v0.49 在 cfg=1.0 时会跳过无条件分支。SD1.5 的 negative 词库不应无条件迁移。

4. **“`//` 是普通字符” → 它是前端注释标记，会删掉该行剩余内容。**
   提示词里的网址、`a//b` 这类写法会被截断；注释放单独一行，或避免使用。

5. **“embedding 写错名字会报错” → 后端只打警告并忽略。**
   `embedding:EasyNegative` 文件名拼错时，提示词照常编码，只是没有嵌入效果；检查控制台警告，并确认 embedding 与 SDXL/SD1.5 架构匹配。

6. **“条件节点只是装饰，最后拼成一句话就行” → Combine/Concat/Average 改的是张量与元数据。**
   分开编码的短提示、区域元数据、掩码与时间步范围都不是字符串能表达的；反过来，用错节点（例如把 Combine 结果接到 Concat 的 from）会静默丢失条件并只留一条警告。

## 进阶：再往深一层

**条件的时间步范围。** `ConditioningSetTimestepRange` 可以只在采样前段或后段应用某组条件：例如前段用构图/风格提示，后段用细节提示。它改的是条件生效的进度范围，不同的调度器与 `start/end` 语义需要实测；Ch 09 的两遍生成会再次遇到“不同阶段用不同提示/denoise”的思路。

**`ConditioningMultiply` 与 `ConditioningSetAreaStrength`。** 除了权重括号，v0.49 还内置了直接缩放条件张量的 `ConditioningMultiply`（`multiplier` 默认 1.0，范围 -100 到 100）和调整区域强度的 `ConditioningSetAreaStrength`。它们作用在编码后的条件上，和提示词括号不是同一层；调参时一次只动一层。

**CLIP 层选择。** `ClipSetLastLayer` 可以修改 CLIP 输出的层（例如 `-1` 为最后一层，`-2` 为倒数第二层）。这是老 SD 工作流里的风格微调手段，对新家族（T5、Qwen-VL）的行为不同；没有明确目标时保持默认 `-1`。

**给提示词做版本记录。** 把每次实验的完整文本、seed、模型与条件节点结构存进工作流 JSON 或笔记。ComfyUI 的输出图片可以内嵌工作流元数据（Ch 02），拖回画布即可恢复当时的提示词与参数；这比截图可靠。

## 动手练习

1. 用同一个 SD1.5 checkpoint、固定 seed、20 步、CFG 7、512×512，只改一个变量的权重：分别跑 `(red:1.0)`、`(red:1.2)`、`(red:1.5)`、`(red:3.0)`。验收：你能指出从哪个值开始出现色彩或结构异常，并记录在实验表里。
2. 写两条短提示：一条主体，一条风格/光线；分别用单个 `CLIPTextEncode` 和 `ConditioningCombine` 两种方案生成，其他条件不变。验收：能说出两种方案在构图、风格强度上的差异，并解释为什么 Combine 不是简单拼字符串。
3. 在提示词里加入 `//` 行内注释与一个 `http://` 文本，观察（或在节点里预览提交文本）被截断的结果。验收：能写出前端正则剥离注释的规则，并给出一个不会误伤的写法。
4. 用一个 `embedding:`（例如你自己下载且与架构匹配的 embedding）做开关对照。验收：能区分“文件缺失时的警告”和“实际生效后画面变化”，并记录 embedding 文件名与架构。
5. 打开任意一个官方 Flux 或 Qwen-Image 工作流模板，记录它的 positive/negative 接法与 CFG/guidance 数值；用一句话解释为什么不能把 SD1.5 的 negative 词库直接搬过去。验收：说明中引用模板中的实际节点名（如 `ConditioningZeroOut`、`FluxGuidance`）。

## 本章重点整理

- `CLIPTextEncode` 把 `text` 与 `CLIP` 编码成 `CONDITIONING`；它是嵌入张量加元数据的列表，不是字符串。`clip` 为 `None` 时会报错。
- 文本编码器差异决定语言能力、上下文长度与权重支持：CLIP-L 默认 77 token 分批；Flux 的 T5XXL 无 77 硬上限、最短补 256；Qwen-Image 用 Qwen2.5-VL 并套聊天模板；Z-Image 模板用 `lumina2` 类型的 Qwen3-4B；Flux.2 的 Mistral3 tokenizer 在 v0.49 关闭了权重。
- 官方语法：`(text:1.2)` 调权重，裸括号默认 1.1，`\(` 转义；`embedding:name` 需放在 `models/embeddings` 且匹配架构；`{a|b}` 动态提示；`//` 与 `/* */` 由前端剥离。
- 嵌套裸括号按 1.1^n 累乘，显式权重覆盖外层；权重作用在相对空 token 嵌入的插值上，过大破坏分布。
- 条件节点：Combine 拼列表，Concat 拼 token 序列（from 只取第一个），Average 加权混合嵌入，Set Area/Set Mask 写入空间元数据，ZeroOut 清零。
- CFG 公式为 `uncond + (cond - uncond) * cfg`；v0.49 在 cfg=1 时跳过无条件分支，因此负向条件不一定参与。Flux 使用 guidance，官方教程说明不需要负向提示词。
- 单变量实验：固定模型、seed、分辨率、步数、CFG、采样器与 denoise，一次只改一个变量，每个变体至少跑两个 seed，并记录可比较的观察。

## 自我检核

- [ ] 不看笔记，能画出 `CLIPTextEncode` 到 `KSampler` 的连线，并说出 `CONDITIONING` 结构里至少两类信息吗？
- [ ] 为什么 `((cat:0.5))` 的结果不是 0.55 或 0.605，而是 0.5？`((cat))` 又是多少？
- [ ] SD1.5 的 77 token 限制在 v0.49 里表现为截断还是分批？这对长提示的写法有什么影响？
- [ ] 为什么 Qwen-Image 的中文提示词表现和 SD1.5 不同？这属于节点差异还是文本编码器差异？
- [ ] `ConditioningCombine`、`ConditioningConcat`、`ConditioningAverage` 各自改变条件的哪一维？哪一个会给多条件输入打警告？
- [ ] 在 cfg=1 的工作流里，负向提示词为什么可能没有效果？请从 v0.49 采样路径解释。
- [ ] 提示词里出现 `http://example.com` 实际会发生什么？这个行为发生在前端还是后端？
- [ ] 设计一个单变量实验，验证“把主体和风格分开编码是否更好”，写出固定项、变量与验收标准。

## 延伸阅读

- **[CLIP Text Encode (Prompt)](https://docs.comfy.org/built-in-nodes/ClipTextEncode)**
  - 读“Prompt Features”下的 Embedding Models、权重调节（Prompt Weight 小节）、Wildcard/Dynamic Prompts 三节；能核对官方支持的权重、转义与 embedding 语法。前提：已搭过一条文生图工作流。
- **[Conditioning (Combine)](https://docs.comfy.org/built-in-nodes/ConditioningCombine)**
  - 读说明、比较图与 Usage Scenarios；能理解为什么分开编码主体与风格可能比一句长提示更准确，以及 Combine 是列表拼接。前提：知道 `CONDITIONING` 是节点间的数据类型。
- **[Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598)**
  - 读摘要与第 2–3 节的 CFG 推导；能把“正向/负向条件 + CFG”的公式与每步去噪对应起来。前提：了解扩散模型去噪与条件输入的基本概念（Ch 04）。
- **[Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020)**
  - 读摘要、训练目标与 zero-shot 分类部分，重点理解图文对比学习如何得到可对齐的文本/图像嵌入；能补充 CLIP 为什么能用文本向量影响图像生成。前提：知道向量与余弦相似度的概念。
- **[FLUX.1 Text-to-Image in ComfyUI](https://docs.comfy.org/tutorials/flux/flux-1-text-to-image)**
  - 读 `DualCLIPLoader` 配置、negative prompt 说明与 guidance 设置网格；能比较 Flux 与 SD1.5 在条件机制上的差异。前提：已读 Ch 05 的 Flux 模型组成。

→ [Ch 07 图生图与重绘强度：VAE 编解码、denoise 与结构保留](./07-image-to-image-and-denoise.md)
