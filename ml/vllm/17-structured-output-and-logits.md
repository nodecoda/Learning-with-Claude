# Ch 17 — 结构化输出与 logits processor

> **目标**：理解约束解码（constrained decoding）如何用 grammar 状态机与位掩码（bitmask）在采样前把非法 token 的 logits 置为 `-inf`；走通 0.35.0 里 `StructuredOutputManager`、三种 grammar 后端、调度器 `get_grammar_bitmask()` 与 worker 应用 bitmask 的链路；分清 `StructuredOutputsParams`、内置过滤字段与自定义 `LogitsProcessor` 的边界，并解释 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` 为什么存在。
> **环境**：vLLM 0.35.0（V1 引擎，源码 commit `4cc0dd4`，路径相对 `.scratch/vllm-src-v0.35.0/`）；本机 Python 3.14.4、i7-7700、CPU wheel（torch 2.14.0+cpu）。纯 torch 演示与 `StructuredOutputsParams` 校验在本机真跑；真实 `facebook/opt-125m` CPU 引擎只在 `--engine` 模式下跑过一次（共享机器、单实例、跑完即退，启动耗时只作示例）。GPU bitmask kernel（Triton）、xgrammar/guidance/outlines 后端的编译与性能均未在本机实测，标 `guided`。

## 为什么需要这个？

让模型输出合法 JSON、固定枚举值、特定正则格式或某种上下文无关文法（CFG），有三条常见路线，但各有硬伤：

1. **只靠 prompt 提示**：「请输出 JSON」能提高概率，却不能保证语法合法；模型仍可能多一个逗号、漏一个引号，或者输出被截断的半截对象。
2. **微调模型**：需要数据与训练成本，且约束一改就要重训；微调也不能从数学上排除非法 token。
3. **在解码时施加硬约束**：在每一步采样前，根据当前 grammar 状态算出「哪些 token 仍可能走向合法完成」，把这些 token 之外的 logits 全部置为 `-inf`。这样非法 token 的采样概率严格为 0，工程上可以按请求动态切换约束，不需要重训。

vLLM 的 `structured_outputs` 走的是第 3 条路线：请求给一个声明式约束（JSON Schema、正则、选项列表、EBNF 文法或 structural tag），引擎在后台把它编译成 grammar 状态机；采样每步由 grammar 生成 bitmask，worker 把 bitmask 应用到 logits 上，采样后再用 grammar 接受或校验新 token。

除了声明式约束，vLLM 还允许用户写**自定义 logits processor（自定义 logits 处理器）**：一段 Python 代码在采样前修改整批 logits，用它实现业务规则、动态禁选或外部信号注入。0.35.0 的接口与早期版本不同，有一个关键事实必须先钉住：

> **vLLM 0.35.0 的 `SamplingParams` 没有 `logits_processors` 字段。** 自定义 processor 在引擎初始化时通过 `LLM(logits_processors=[...])`、`AsyncEngineArgs(logits_processors=...)` 或 `vllm serve --logits-processors <FQCN>` 加载（`vllm/config/model.py:434`、`vllm/entrypoints/llm.py:229,352`、`vllm/engine/arg_utils.py:838-839,1070`）；每个请求的参数通过 `SamplingParams.extra_args`（在线 API 为 `vllm_xargs`）传入。处理器集合在引擎加载完成后不能按请求动态增删。

本章回答：grammar bitmask 具体长什么样、谁在什么时候生成、怎么乘进 logits；异步编译为什么引出 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`；自定义 processor 的方法契约、槽位生命周期与常见陷阱是什么。

## 先建立直觉

### grammar 是一个「允许下一个 token 集合」的状态机

把约束想象成一个状态机（finite state machine, FSM）。当前已生成 prefix 处于状态 `s`，grammar 能告诉引擎：下一步允许采样的 token 集合 `A(s)`。采到一个 token `t` 后，状态迁移到 `s' = δ(s, t)`：

```
初始状态 s0 ──允许 { '{', '[', ' ', '\n' }──► 采到 '{' ──► 状态 s1
状态 s1     ──允许 { '"', '}' }──────────────► 采到 '"' ──► 状态 s2（进入 key 字符串）
...
若 A(s) 为空：grammar 已终止，或约束无法继续
```

把 `A(s)` 表示成词表大小的位向量：第 `t` 个 bit 为 1 表示 token `t` 允许，0 表示禁止。一个 50272 词表的模型需要 `ceil(50272 / 32) = 1571` 个 int32 字（word）。为了省内存与带宽，词表按 32 个 token 一组打包：

```
vocab:   token 0..31             token 32..63            ...
word 0:  [b0 b1 b2 ... b31]      word 1: [b32 ... b63]   ...
         bit=1 允许, bit=0 禁止

token t 的允许位 = (word[t // 32] >> (t % 32)) & 1
```

应用到 logits 时，不是「乘以 0」，而是把不允许的位置写成负无穷：

即 `logits[t] = -inf`（当 `allowed[t] == 0`），随后 `softmax(logits)` 给禁止 token 的概率严格为 0。

为什么用 `-inf` 而不是乘 0？若把 logits 乘 0，原本的负值或正值都会变成 0，`exp(0)=1`，softmax 反而给它们非零概率；即使先乘 0 再重归一化，也会改变未禁止 token 的相对尺度。`-inf` 让 `exp(-inf)=0`，在 softmax 与 logprob 语义上都保持一致。代价是：**如果一行所有 token 都被置为 `-inf`，该行 softmax 会得到全部 `NaN`**，后续采样直接报错。这是自定义 processor 与 grammar 代码都必须守住的边界。

### 一个约束请求的时间线

```
提交 structured_outputs → Request 初始状态 WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR (request.py:120-125)
  → 输入线程 grammar_init(req) 异步编译，grammar 先是 Future (core.py:1335-1339)
  → 调度等待：未就绪跳过 / 异常记 FINISHED_ERROR / 就绪转 WAITING (scheduler.py:3875-3887)
  → 准入 → execute_model 启动 → get_grammar_bitmask()（与模型前向重叠）
  → worker 掩码 logits → 采样 → accept_tokens 推进 grammar → 下一 step 重复
```

这条时间线里有两个设计点：

- **编译不阻塞调度主循环**：grammar 编译可能是一次昂贵的正则/文法构造，放到线程池（`StructuredOutputManager.executor`）里提交 `Future`。只有使用 `external_launcher` 后端时禁用异步编译，因为该模式下每个 TP rank 各有一个调度器，异步完成时间不同会破坏各 rank 的状态同步假设（`vllm/v1/structured_output/__init__.py:63-72`）。
- **bitmask 计算与模型前向重叠**：`EngineCore.step()` 先以非阻塞方式启动 `execute_model(...)`，在等待返回前调用 `scheduler.get_grammar_bitmask(scheduler_output)`，然后才 `_wait_for_output(future)` 并 `sample_tokens(grammar_output)`（`vllm/v1/engine/core.py:723-728`）。这样 CPU 侧填充 bitmask 的时间可以盖在 GPU 前向时间里。

## 声明式约束：`StructuredOutputsParams` 与后端

### 请求侧参数与互斥校验

`StructuredOutputsParams` 定义在 `vllm/sampling_params.py:102-141`。约束字段一次只能用一种：

| 字段 | 类型 | 语义 |
| --- | --- | --- |
| `json` | JSON Schema 字符串或字典 | 输出必须是符合 schema 的 JSON |
| `regex` | 字符串 | 输出匹配正则（各后端使用 Rust 风格正则语法） |
| `choice` | 字符串列表 | 输出必须是列表中的某一项 |
| `grammar` | EBNF 字符串 | 输出符合上下文无关文法 |
| `json_object` | 布尔 | 输出任意合法 JSON 对象 |
| `structural_tag` | 字符串 | 在指定标签范围内遵循 JSON schema 等结构化格式 |

另有 `disable_any_whitespace`、`disable_additional_properties`、`whitespace_pattern` 等选项。`__post_init__` 统计上述非 `None` 约束的数量，`count > 1` 或 `count < 1` 都抛 `VLLMValidationError`（`sampling_params.py:120-141`）。这意味着空构造或同时给 `choice` 与 `regex` 一样都是配置错误，而不是「取第一个生效」。

`SamplingParams` 里与本章相关的字段集中在 `vllm/sampling_params.py:411-428`：

- `structured_outputs: StructuredOutputsParams | None`（`:412`）；
- `logit_bias: dict[int, float] | None`（`:414`），`from_optional` 会把值截断到 `[-100, 100]`（`:499-524`）；
- `allowed_token_ids: list[int] | None`（`:417`），只保留列表里的 token；
- `extra_args: dict[str, Any] | None`（`:420`），给自定义 processor 与采样实现的任意参数通道；
- `bad_words: list[str] | None`（`:425`），在某个 token 序列完成处禁止继续生成。

再次确认：这个字段列表里**没有** `logits_processors`；在本机 Python 3.14.4 + vllm 0.35.0 中 `hasattr(SamplingParams(), "logits_processors")` 为 `False`，可用 `sp.__struct_fields__` 看到只有 `structured_outputs`、`logit_bias`、`allowed_token_ids`、`extra_args`、`bad_words` 等字段。

### 后端接口与三种实现

后端抽象在 `vllm/v1/structured_output/backend_types.py`：

- `StructuredOutputOptions` 枚举（`:19-25`）：`JSON`、`JSON_OBJECT`、`REGEX`、`GRAMMAR`、`CHOICE`、`STRUCTURAL_TAG`；`StructuredOutputKey` 是 `(选项, 规格字符串)`。
- `StructuredOutputGrammar`（`:31-96`）是请求级状态机，必须实现：
  - `accept_tokens(request_id, tokens) -> bool`（`:35`）：提交 token 并推进状态；返回 `False` 时状态必须不变（`backend_types.py` 的方法说明）。
  - `validate_tokens(tokens) -> list[int]`（`:51`）：只校验、不推进状态，返回可接受的前缀长度；投机解码裁剪草稿用它。
  - `rollback(num_tokens)`（`:65`）：回退状态（投机拒绝或回放场景用）。
  - `fill_bitmask(bitmask, batch_index)`（`:75`）：把当前允许 token 位写入 bitmask 的第 `batch_index` 行。
  - `is_terminated()` 与 `reset()`：是否完成状态机、重置状态。
- `StructuredOutputBackend`（`:98-129`）是引擎级对象，按 `(request_type, grammar_spec, stop_token_ids)` 调 `compile_grammar(...)` 生成上面的 grammar（`:106-126`）；`stop_token_ids` 是请求的 EOS 与用户 stop token，在 grammar 未终止前会被屏蔽（源码注释 `:118-121`）。

`StructuredOutputManager._get_backend()`（`vllm/v1/structured_output/__init__.py:131-160`）按名字懒加载三种实现：

| 后端 | 入口 | 说明 |
| --- | --- | --- |
| xgrammar | `vllm/v1/structured_output/backend_xgrammar.py:38`，`compile_grammar:119`，`fill_bitmask:299` | 与 xgrammar 的 `GrammarMatcher` 交互；文档默认 `auto` 会按请求选择合适后端 |
| guidance | `vllm/v1/structured_output/backend_guidance.py:132`，`compile_grammar:188`，`fill_bitmask:314` | 基于 llguidance 后端 |
| outlines | `vllm/v1/structured_output/backend_outlines.py:38`，`compile_grammar:58`，`fill_bitmask:173` | 文档提到所有后端的正则使用 Rust 风格语法 |

0.35.0 的重要变更：**`lm-format-enforcer` 后端已移除**。原先设置 `--structured-outputs-config.backend lm-format-enforcer` 或 `structured_outputs_config={"backend": "lm-format-enforcer"}` 的部署要改用 `auto`（默认）或显式指定 `xgrammar` / `guidance` / `outlines`，并先验证原有正则与 JSON schema 在 Rust 正则语法下仍然成立（`docs/features/structured_outputs.md`）。文档同时提示：默认后端是 `auto`，由引擎按请求选择；需要可预测行为或排查兼容问题时，显式指定后端。本机没有做三后端的编译与吞吐对比，相关性能结论标 `guided`。

## 自定义 logits processor：0.35.0 的 V2 接口

### 加载方式与参数传递

自定义 processor 的完整加载矩阵见 `docs/features/custom_logitsprocs.md`：

- 通过 FQCN（全限定类名，`dotted.module.path:ClassName`）传给 `LLM(...)` / `AsyncEngineArgs(...)`，或 CLI `vllm serve --logits-processors <FQCN>`。
- 通过 Python entry point 组 `vllm.logits_processors` 注册，安装后 vLLM 初始化时自动扫描加载。
- 离线场景可直接传类对象给 `LLM` 构造函数。
- 处理器在引擎初始化时加载完毕，运行期间不能按请求动态加载新类。

类必须继承 `vllm.v1.worker.gpu.sample.logits_processor.LogitsProcessor`（`vllm/v1/worker/gpu/sample/logits_processor/interface.py:92`），否则加载时会报错。接口方法：

| 方法 | 作用 | 关键约束 |
| --- | --- | --- |
| `__init__(self, vllm_config, req_states)` | 捕获生命周期常量 | `req_states` 提供只读的设备侧状态与 batch 常量（`interface.py:28-60`）：`device`、`max_num_reqs`、`vocab_size`、已提交 token 历史 `all_token_ids`、`prompt_len`、`prefill_len`、`total_len` |
| `validate_params(cls, sampling_params)`（classmethod） | 在请求准入时校验自定义参数 | 非法参数直接以 `ValueError` 失败，不进入采样器；建议用 `SamplingParams.extra_args` 传参（`docs/features/custom_arguments.md`） |
| `add_request(self, req_idx, sampling_params) -> bool` | 为进入 batch 的请求初始化槽位状态 | 槽位通过 free list 复用，**必须完整重写或复位所有状态**；返回本请求是否需要该 processor，全批都返回 `False` 时可跳过处理管线 |
| `apply_staged_writes(self)`（可选） | 把 `add_request()` 暂存在 host 的状态刷到 device | 在每个有新请求准入的 step、模型前向之前调用；每步变化的数据应从 `ctx` 读取 |
| `apply(self, logits, ctx) -> torch.Tensor` | 对整批 logits 做变换 | `logits` 形状为 `[num_logits_rows, vocab_size]`，可原地修改；**一行 logits 不等于一个请求**，投机解码下一个请求有多行；必须用 `ctx.expanded_idx_mapping` 过滤行 |

`LogitsContext`（`interface.py:64-90`）提供本步布局：`expanded_idx_mapping`（行 → 请求槽位）、`idx_mapping` / `idx_mapping_np`（batch 位置 → 槽位）、`expanded_local_pos`、`input_ids`、`pos`、`seq_lens_upper_bound_np`。接口文档特别注明：`apply()` 在**内置 bias、penalty、bad-words 与 grammar 阶段之后，temperature、min_p、top-k/top-p 之前**执行，因此它看到的是未经温度/top-p 缩放、但已被 grammar 掩码后的 logits；它不能把被 grammar 掩为 `-inf` 的 token 重新「救活」。思考预算（thinking budget）的强制逻辑在 `apply()` 之后运行，并在预算耗尽时覆盖 processor 的修改。

### 管线顺序为什么不可交换

GPU 采样器的内置列表在 `vllm/v1/worker/gpu/sample/sampler.py:64-76` 按固定顺序构造：

```python
# vllm/v1/worker/gpu/sample/sampler.py:69-76（源码摘录，8 行）
        # List order is pipeline order: bias adds, penalties scale, so the
        # two do not commute.
        self.logits_processors: list[LogitsProcessor] = [
            logit_bias_state,
            self.penalties_state,
            bad_words_state,
            *custom_logits_processors,
        ]
```

注释写明了原因：`logit_bias` 是加法偏置，重复/频率惩罚是按 token 历史对 logits 做缩放（乘法/减项），两者不满足交换律。若交换顺序，同一个 bias 会被惩罚系数缩放，结果不同。自定义 processor 被追加在三个内置阶段之后，因此它看到的 logits 已包含 bias/penalty/bad-words 的结果。grammar bitmask 则由 ModelRunner 在调用 sampler 之前先应用到 logits 上（`model_runner.py:1768-1781`）。

`SamplingParams` 里另外三个内置过滤字段可以直接按请求使用，不需要写 processor：

- `logit_bias`：给 token 加有限偏置，值被截断到 `[-100, 100]`（`sampling_params.py:499-524`）；有限偏置是「软」调整，不等同于禁止。
- `allowed_token_ids`：白名单，只保留这些 token；CPU 实现里的缓冲区上限是 `MAX_NUM_ALLOWED_TOKEN_IDS = 1024`（`vllm/v1/worker/cpu/logits_processors.py:21`）。
- `bad_words`：在「即将完成某个禁词序列」的位置屏蔽末 token；CPU 实现里 `MAX_NUM_STOP_TOKEN_IDS = 128`（`:23`），`MAX_NUM_LOGIT_BIAS_TOKENS = 1024`（`:22`）。

## 代码：纯 torch 演示与真实 CPU 引擎

`ml/vllm/code/17_logits_processor_demo.py` 默认只跑纯 torch 部分；加 `--engine` 才会加载真实 `facebook/opt-125m` 引擎。默认运行：

```bash
cd /data/Learning-with-Claude
.scratch/vllm-env/bin/python ml/vllm/code/17_logits_processor_demo.py
```

### A. 自定义 processor / ban 列表：把指定 token 置为 `-inf`（真实输出，节选）

```
masked logits（原始两行 logits 见脚本输出，此处节选）:
 tensor([[ 2.0000,  1.5000,    -inf, -0.5000,  0.2500,    -inf, -1.0000,    -inf],
        [ 0.1000,    -inf,  1.2000,    -inf,    -inf,  0.5000,    -inf,  2.2000]])
argmax before: [2, 3]
argmax after : [0, 7]
banned probs are exactly 0: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
```

两行分别代表两个请求的 logits；第一行禁 `{2,5,7}`，第二行禁 `{1,3,4,6}`。置 `-inf` 后 argmax 从 `[2,3]` 变为 `[0,7]`，被禁 token 的 softmax 概率严格为 0。脚本里的 `BanTokenLogitsProcessor` 实现了 0.35.0 V2 接口：

- `__init__` 分配按 `max_num_reqs` 大小的 host/device 禁选表，初值 `-1` 表示未启用；
- `validate_params` 检查 `extra_args["ban_token"]` 在 `[0, 50272)`；
- `add_request(req_idx, sampling_params)` 无条件覆写该槽位的值（没有 `ban_token` 就写 `-1`），返回是否启用；
- `apply_staged_writes()` 用 `copy_(non_blocking=True)` 把 host 状态刷到 device；
- `apply(logits, ctx)` 通过 `ctx.expanded_idx_mapping` 找到每行所属槽位，再把对应列置 `-inf`。它只修改命中行，其他行保持原样。

### B. grammar bitmask：32 位打包与解包（真实输出，节选）

```
packed int32 bitmask (hex): [['0x0000005B'], ['0x000000A5']]
bitmask 与 ban 列表等价: True
```

`0x5B = 0b0101_1011`，从低位到高位对应 token 0–7：允许 `{0,1,3,4,6}`；`0xA5 = 0b1010_0101` 对应允许 `{0,2,5,7}`。脚本的 `pack_allowed` / `unpack_bitmask` / `apply_grammar_bitmask` 复刻了 CPU 侧 `CPUStructuredOutputsWorker.apply_grammar_bitmask` 的位运算：先按 `token_ids // 32` 取 word，再右移 `token_ids % 32` 取最低位，最后 `masked_fill_(~allowed, -inf)`。`bitmask 与 ban 列表等价: True` 说明用 bitmask 与用显式禁选列表得到的 logits 完全一致。

### C. 采样验证：被禁 token 的计数为 0（真实输出）

```
row0 4000 次采样计数: {0: 2073, 1: 1274, 2: 0, 3: 153, 4: 376, 5: 0, 6: 124, 7: 0}
banned {2,5,7} 的计数: {2: 0, 5: 0, 7: 0}
```

`torch.manual_seed(0)` 后对 row0 的 softmax 分布做 4000 次 `torch.multinomial`。被禁的 `{2,5,7}` 计数严格为 0；这验证的是「mask → softmax → sample」整条链，而不只是 logits 数组本身。

### D. 故意改错：整行全禁的后果（真实报错）

脚本故意把整个词表都置为 `-inf`，观察真实异常：

```
softmax(all -inf): tensor([[nan, nan, nan, nan, nan, nan, nan, nan]])
RuntimeError: probability tensor contains either `inf`, `nan` or element < 0
ValueError: all tokens in a row are masked; leave at least one unmasked
```

第一行是纯 torch 的 `softmax` 结果：整行 `NaN`；接着 `torch.multinomial` 抛出真实的 `RuntimeError`（消息包含 `inf`、`nan` 或负值）。脚本里的 `safe_ban_logits` 提供了带守卫的修复：只要某行全被置为 `-inf` 就抛 `ValueError`，把错误提前到能定位的调用点，而不是把 `NaN` 带进采样。vLLM 内置的 CPU stop-token 逻辑会在 `restore_when_all_masked` 下保护停止 token（`vllm/v1/worker/cpu/logits_processors.py:190-207`），但该机制只在特定条件下恢复停止 token，不能替代自定义 processor 自己的守卫；更细致的取舍见下一节。

### E. `StructuredOutputsParams` 互斥校验（真实报错）

```
VLLMValidationError: You must use one kind of structured outputs constraint but none are specified: {'json': None, 'regex': None, 'choice'...
VLLMValidationError: You can only use one kind of structured outputs constraint but multiple are specified: {'json': None, 'regex': 'y.*',...
```

脚本分别构造空参数与同时给 `choice`/`regex` 的参数，两者都在构造期被 `__post_init__` 拒绝。实际部署时这类错误会以请求校验失败返回，而不是等到采样时才发现约束冲突。

### F. 真实 CPU 引擎：请求级禁选生效（共享机器，仅一次实测）

默认纯 torch 运行不加载模型。为了验证「自定义 processor 在真实 vLLM 0.35.0 引擎里确实生效」，本机用下面的命令跑过一次（单引擎实例、一次生成、跑完即退）：

```bash
cd /data/Learning-with-Claude && LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so TRITON_DEFAULT_BACKEND=cpu \
  .scratch/vllm-env/bin/python ml/vllm/code/17_logits_processor_demo.py --engine
```

真实输出（`facebook/opt-125m`，`max_model_len=256`，`gpu_memory_utilization=0.4`，`enforce_eager=True`，prompt `"Hello, my name is"`，`temperature=0.0`，`max_tokens=8`）：

```
load_seconds=47.91
ban_token=344
output_token_ids: [229, 5236, 7436, 8, 38, 524, 10, 1294]
text: ' Kaitlyn and I am a student'
total_seconds=50.43
```

读法：

- 加载模型与引擎初始化占了 47.91 秒，总耗时 50.43 秒；这是共享 CPU 机器上的一次示例，不代表稳定基准，不能拿它推断 GPU 或线上延迟。
- `ban_token=344` 在 OPT 词表里解码为 `' J'`。Ch 00 里无约束 greedy 输出以 `' J'` 开头；这次请求通过 `SamplingParams(extra_args={"ban_token": 344})` 把它禁掉，greedy 首 token 变为 229（`' K'`），生成 `' Kaitlyn and I am a student'`。`[229, 5236, 7436, 8, 38, 524, 10, 1294]` 逐段解码就是 `' K' + 'ait' + 'lyn' + ' and' + ' I' + ' am' + ' a' + ' student'`。
- 该验证走的是 `LLM(logits_processors=[BanTokenLogitsProcessor])`，不是 `SamplingParams` 字段。在本机 x86 CPU 上，`CPUModelRunner` 继承 `GPUModelRunner`（`vllm/v1/worker/cpu/model_runner.py:10`），后者在 `load_model()` 里构造 `Sampler` 时调用 `build_custom_logits_processors(...)`，把 `ModelConfig.logits_processors` 加载为 V2 对象（`vllm/v1/worker/gpu/model_runner.py:506-510,526-540`）。因此 CPU 引擎也走这条自定义 processor 管线；这是本机实测能成功的原因，其他平台的 standalone CPU runner 走 `CPUSampler`（`vllm/v1/worker/cpu/standalone_model_runner.py:284`），需按对应版本源码确认行为。

## 底层机制：bitmask 从调度器到 logits

### 1. 调度器：哪些请求需要 bitmask

`Scheduler.get_grammar_bitmask()` 在 `vllm/v1/core/sched/scheduler.py:2373-2395`：

```python
# vllm/v1/core/sched/scheduler.py:2373-2395（源码摘录，节选 12 行）
    def get_grammar_bitmask(
        self, scheduler_output: SchedulerOutput
    ) -> GrammarOutput | None:
        if not scheduler_output.has_structured_output_requests:
            return None

        structured_output_request_ids = [
            req_id
            for req_id in scheduler_output.num_scheduled_tokens
            if (req := self.requests.get(req_id))
            and (req.use_structured_output and not req.is_prefill_chunk)
        ]
        # 随后调用 structured_output_manager.grammar_bitmask(...) 并返回 GrammarOutput
```

要点：

- 只收集本步出现在 `num_scheduled_tokens` 里的请求，避免为未调度请求生成掩码。
- 请求必须 `use_structured_output` 且 `not req.is_prefill_chunk`。非最终 prefill chunk 不采样 token，也就不需要 bitmask；`_update_after_schedule()` 里同步维护 `scheduler_output.has_structured_output_requests`，只有非 prefill chunk 的结构化请求才把它置为真（`scheduler.py:1946-1948`）。
- `has_structured_output_requests` 为假时直接返回 `None`，普通请求没有额外开销。
- 传入 `scheduled_spec_decode_tokens`，因为投机解码下一个请求要验证 K 个草稿 + 1 个 bonus，需要多行掩码。

### 2. Manager：多行布局与 `mask_stride`

`StructuredOutputManager.grammar_bitmask()` 在 `vllm/v1/structured_output/__init__.py:353-483`。核心布局：

```
max_num_spec_tokens = num_speculative_tokens        # 例如 K=3
is_diffusion = model_config.is_diffusion
mask_stride = max_num_spec_tokens + (0 if is_diffusion else 1)

每个结构化请求占 mask_stride 行：
  非投机（K=0）: stride = 1        → 1 行（本步采样的 token）
  投机 K=3:      stride = 4        → 3 个草稿位置 + 1 个 bonus/采样位置
  diffusion:     stride = K        → 没有 bonus 位

全局 buffer: max_num_seqs * (1 + max_num_spec_tokens) 行 × ceil(vocab/32) 个 int32
```

首次需要时用 `allocate_token_bitmask(max_batch_size * (1 + max_num_spec_tokens), vocab_size)` 分配（`__init__.py:368-377`）。`allocate_token_bitmask` 返回全 `-1` 的 int32 张量（`vllm/v1/structured_output/utils.py:55-57`），即「所有 token 默认允许」；`_full_mask` 也是 `torch.tensor(-1, dtype=torch.int32)`（`__init__.py:75`）。

填充时（`__init__.py:400-483`）对每个请求：

- 取出该请求的 `scheduled_spec_decode_tokens.get(req_id, [])`，用 `strip_speculative_padding()` 去掉 `-1` 哨兵及其后续位置。`-1` 是调度器用于 cudagraph 对齐或占位的值，grammar 不能把它当合法 token。
- 通过 `_get_constraint_bounds()` 跳过 reasoning 结束前的约束段（reasoning parser 场景）；`masked_ids` 标记 reasoning 结束时必须屏蔽的 token（例如隐式结束思考的控制 token）。
- 对每个 `tokens_to_mask` 位置（草稿 token 再拼接一个 `-1` 表示 bonus 位；diffusion 不拼）：
  - 合法位置调用 `grammar.fill_bitmask(self._grammar_bitmask, base_index + i)` 写入允许位；
  - 已 padding 或 grammar 判定非法之后，后续位置统一填 `_full_mask` 并标记不再推进；
  - 若 `i >= grammar_start`，用 `grammar.accept_tokens(req_id, [token])` 推进「临时模拟」状态，最后统一 `grammar.rollback(state_advancements)` 回到本步开始时的状态——因为真正的状态提交要等采样结果回来，由 `accept_tokens()` 在 `update_from_output()` 里做。
- 当 `len(structured_output_request_ids) > 128` 且 `max_num_spec_tokens == 0` 时，使用线程池并行填充（阈值见 `__init__.py:77-99`）；否则串行填充。

最终返回一个 `np.ndarray`（int32），按 `structured_output_request_ids` 的顺序排列每个请求的 `mask_stride` 行。

### 3. Worker：解包 bitmask 并置 `-inf`

CPU 侧的实现 `CPUStructuredOutputsWorker.apply_grammar_bitmask()` 在 `vllm/v1/worker/cpu/structured_outputs.py:20-59`，核心 11 行：

```python
# vllm/v1/worker/cpu/structured_outputs.py:49-59（源码摘录，11 行）
        logit_rows = starts[active] + positions[active]
        packed = torch.from_numpy(grammar_bitmask).to(logits.device)[active]
        token_ids = torch.arange(
            logits.shape[1], dtype=torch.int64, device=logits.device
        )
        words = packed[:, token_ids // 32]
        allowed = ((words >> (token_ids % 32)) & 1).bool()

        masked_logits = logits.index_select(0, logit_rows)
        masked_logits.masked_fill_(~allowed, -torch.inf)
        logits.index_copy_(0, logit_rows, masked_logits)
```

读法：

- 先按 `grammar_req_ids` 与每个请求的 `mask_stride` 生成 `(request, position)` 映射；请求在 `input_batch.req_ids` 中的次序决定基础行。
- `starts = cu_num_logits[req_indices]`、`ends = cu_num_logits[req_indices + 1]`，`active = positions < ends - starts`。若某个请求本步实际 logits 行数少于 `mask_stride`（例如 adaptive verification 裁剪或 padding 位置），超出部分直接跳过，不会越界写到下一个请求的行上。
- `words = packed[:, token_ids // 32]` 取每个 token 所在的 word；`allowed = ((words >> (token_ids % 32)) & 1).bool()` 取对应 bit；`masked_fill_(~allowed, -inf)` 禁止不允许的位置。
- 只对 `logit_rows` 做 `index_select` / `index_copy_`，其他请求的行不受影响。

GPU 侧 `StructuredOutputsWorker`（`vllm/v1/worker/gpu/structured_outputs.py:30-86`）走同样的 `mask_stride` 映射，但通过 CUDA stream 异步 H2D 拷贝 bitmask 与映射，再启动 Triton kernel `_apply_grammar_bitmask_kernel`。这段代码需要 CUDA，本机未实测，标 `guided`；语义与 CPU 版本一致（1 = 允许，0 = `-inf`，跳过超出 `cu_num_logits` 的位置）。

### 4. 采样之后：`accept_tokens` 与 `FINISHED_ERROR`

`update_from_output()` 拿到新 token 后调用 `structured_output_manager.accept_tokens(request, new_token_ids)`（`scheduler.py:2603-2614`）：

- 如果 `accept_tokens` 返回 `False`，日志记录 `"Unexpected: grammar rejected tokens ... Terminating request."`，请求被置为 `FINISHED_ERROR`、`resumable=False`。正常情况下 grammar bitmask 已经排除了非法 token；走到这里说明出现了状态与掩码不一致、或内部错误，vLLM 选择快速失败而不是静默产出非法结构。
- `accept_tokens` 内部先用 `_get_constraint_bounds(..., spec_tokens_committed=True)` 跳过 reasoning 结束前不应提交给 grammar 的前缀；之后才调用 `grammar.accept_tokens(request_id, new_token_ids[grammar_start:])` 推进状态（`structured_output/__init__.py:485-505`）。如果 grammar 推进失败，状态保持不变（接口约定）。

### 5. 与投机解码、`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` 的交叉

- **投机解码**：bitmask 的 `mask_stride = K + 1` 正是为草稿与 bonus 位置准备多行掩码。调度器在 `update_draft_token_ids()` 里调用 `trim_spec_tokens()`（`structured_output/__init__.py:328-351`）：先 `strip_speculative_padding()` 去掉 `-1`，再 `validate_tokens()` 只取 grammar 接受的草稿前缀；若 grammar 已终止则直接截断到 `grammar_start`。这与 [Ch 16 — 投机解码](./16-speculative-decoding.md) 的「拒绝回退」互补：能提前判定非法的草稿在调度侧就裁掉，验证时仍可能发现位置级拒绝。
- **`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`**：普通请求初始是 `WAITING`，带 `structured_output_request` 的请求在 `Request.__init__` 里直接设为 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`（`vllm/v1/request.py:120-125`）。`_is_blocked_waiting_status()` 把它与远程 KV、流式输入并列为阻塞等待状态（`scheduler.py:2890-2895`）；`_enqueue_waiting_request()` 会把这类请求额外放进 `deferred_waiting`（`scheduler.py:2917-2920`）。调度 waiting 时，`_handle_blocked_waiting_request()`（`scheduler.py:3875-3887`）：
  - grammar 还是 `None`（Future 未贴回结果）→ 返回 `False`，本步跳过，不把请求当作普通 WAITING 排队；
  - grammar 是 `Exception` → 写入 `grammar_compile_error_reqs[request_id] = RequestError(code="validation_error", message=...)`，返回 `False`；随后 `update_from_output()` 把这些请求以 `FINISHED_ERROR` 结束（`scheduler.py:2734-2760`），不会影响同批其他请求；
  - grammar 已就绪 → 把状态改回 `WAITING`，本步继续参与准入。

  所以看到 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` 不是死锁，而是「grammar 还在后台编译」的正常瞬态；只有编译异常才会让该请求失败。`external_launcher` 后端禁用异步编译，正是为了让各 TP rank 在同一时刻完成这个状态转换，避免确定性假设被破坏（`structured_output/__init__.py:63-72`）。

### 6. CPU 内置过滤器的边界

CPU 上的内置 logits 处理由 `CPULogitBiasState`、`CPUPenalties`、`CPUBadWords` 等实现（`vllm/v1/worker/cpu/logits_processors.py`），用于 standalone CPU runner 或 CPU 内置路径。它们维护固定大小的每个请求槽位缓冲区（allowed token 1024、logit bias 1024、stop token 128）。与结构化输出相关的一个细节是 `restore_when_all_masked`：当请求带 `structured_outputs` 时，若停止 token 被 grammar 掩码全部屏蔽，内置逻辑可以恢复停止 token，避免生成永远无法结束或整行全 `-inf`（`:190-207`）。这是引擎内置的特殊保护；自定义 processor 不应依赖它，仍应对自己的掩码结果做「至少留一个非 `-inf`」的检查。

## 对比与取舍

### 声明式约束 vs 自定义 processor vs 内置字段

| 维度 | `structured_outputs`（grammar） | 自定义 `LogitsProcessor` | `logit_bias` / `allowed_token_ids` / `bad_words` |
| --- | --- | --- | --- |
| 表达能力 | JSON Schema、正则、枚举、EBNF、structural tag | 任意 Python 逻辑（业务规则、动态掩码、外部信号） | 有限偏置、白名单、禁词序列 |
| 约束强度 | 硬约束（bitmask `-inf`，非法 token 概率 0） | 取决于实现；同样可置 `-inf` | `logit_bias` 是软偏置（截断 ±100）；白名单/禁词是硬过滤 |
| 加载时机 | 请求级构造 `StructuredOutputsParams` | 引擎初始化时加载类，不能按请求加载新代码 | 请求级 `SamplingParams` 字段 |
| 跨请求状态 | 每个请求独立 grammar | 槽位复用，`add_request` 必须重置状态 | 引擎维护 per-slot 状态，按请求设置 |
| 异步/调度集成 | 编译 Future、`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`、调度器生成 bitmask | 采样器内按 batch 调用；不参与 grammar 状态机 | 采样器内置管线 |
| 投机解码 | `mask_stride = K+1`、`trim_spec_tokens`、多行掩码 | 需按 `ctx.expanded_idx_mapping` 处理多行；`apply` 在验证采样路径中同样被调用 | 内置字段随 `apply_sampling_params` 处理 |
| 主要风险 | 编译失败、正则语法迁移、约束不可满足、后端依赖 | 全禁导致 `NaN`、槽位状态泄漏、行映射错误、破坏分布 | 有限偏置不保证 0 概率；白名单/禁词缓冲区有上限 |

### 三种 grammar 后端怎么选

- 默认 `auto` 由引擎按请求挑选；如果不希望不同请求落到不同后端，或在排查兼容性，显式设置 `--structured-outputs-config.backend xgrammar|guidance|outlines`。
- 三个后端的正则都是 Rust 风格，从旧版本（尤其 `lm-format-enforcer`）迁移时，先验证正则与 schema；0.35.0 已移除 `lm-format-enforcer`。
- 三种后端的编译耗时、掩码填充吞吐、对复杂 schema 的支持度需要目标硬件与负载下实测，本机没有跑三后端对比，相关结论标 `guided`。可以先把「功能能否编译」与「吞吐」分开验证：先显式指定后端跑通正确性，再做 A/B。

## 踩雷集锦

1. **错误直觉**：在 0.35.0 里用 `SamplingParams(logits_processors=[...])` 传自定义处理器。  
   **正确认识**：0.35.0 的 `SamplingParams` 没有 `logits_processors` 字段（本机 `hasattr` 为 `False`）。自定义类通过 `LLM(logits_processors=[...])` / `AsyncEngineArgs` / `--logits-processors` 在引擎级加载，或通过 `vllm.logits_processors` entry point 注册；每请求参数放 `SamplingParams.extra_args`（在线 API 为 `vllm_xargs`）。

2. **错误直觉**：把所有 token 都禁掉最多只是采样不到东西，不会崩。  
   **正确认识**：整行 logits 都是 `-inf` 时 `softmax` 得到全 `NaN`，`torch.multinomial` 抛出真实的 `RuntimeError: probability tensor contains either 'inf', 'nan' or element < 0`。自定义 processor 必须在修改后保证每行至少有一个可行 token；内置的 `restore_when_all_masked` 只针对特定 stop-token 场景，不能当作通用兜底。

3. **错误直觉**：processor 的 `add_request()` 只在请求首次进入时调用，状态没重置也不会影响下一个请求。  
   **正确认识**：请求槽位通过 free list 循环复用，`add_request()` 可能落到前任请求用过的槽位；`interface.py:95-97` 明确要求完整初始化或中和所有 per-slot 状态。示例 `BanTokenLogitsProcessor.add_request()` 对没有 `ban_token` 的请求也写入 `-1`，就是为避免旧禁选泄漏。

4. **错误直觉**：`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` 说明请求卡住了，应该像普通 `WAITING` 一样立刻调度。  
   **正确认识**：这是异步 grammar 编译期间的正常阻塞态：`grammar_init()` 提交 Future，scheduler 在 grammar 为 `None` 时跳过；就绪后自动转为 `WAITING`，异常则登记 `grammar_compile_error_reqs` 并以 `FINISHED_ERROR` 结束该请求。把它当普通 WAITING 强行采样会绕过 grammar 掩码。

5. **错误直觉**：自定义 processor 的 `apply(logits, ctx)` 每行就对应一个请求，可以按 `logits.shape[0]` 与请求索引一一映射。  
   **正确认识**：`apply()` 按 logits 行运行，行与请求不是一一对应：每步行顺序会重排，投机解码下一个请求拥有多行（`docs/features/custom_logitsprocs.md` 与 `interface.py:64-90`）。必须通过 `ctx.expanded_idx_mapping` 找每行所属槽位，并像示例那样只在命中行上修改；`add_request()` 返回 `False` 的行也仍会出现在 `apply()` 的整批输入里，需要过滤。

## 进阶：再往深一层

- **异步编译与 TP 确定性**：`StructuredOutputManager` 在初始化时创建 `ThreadPoolExecutor`；`grammar_init()` 把 `_create_grammar()` 提交到 executor，返回 `Future`（如果不是 `external_launcher`）。`external_launcher` 下每个 TP rank 有独立调度器，异步完成时序不同会让不同 rank 在 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR → WAITING` 的转换上错开，破坏其确定性假设，因此禁用异步（`__init__.py:63-72`）。这是「性能优化必须服从分布式确定性」的一个直观例子。
- **`grammar_bitmask` 与 `full cudagraph`**：投机解码时 bitmask 行数按 `max_num_seqs * (1 + max_num_spec_tokens)` 预分配，行布局固定，便于和静态图配合；adaptive verification 可能让实际 logits 行数小于 `mask_stride`，CPU/GPU worker 都通过 `cu_num_logits` 的 `active` 判断跳过超出位置（CPU `structured_outputs.py:43-47`；GPU 注释 `gpu/structured_outputs.py:46-48`）。
- **`accept_tokens` / `validate_tokens` / `rollback` 三件套**：`validate_tokens` 不推进状态，用于投机草稿预览（`trim_spec_tokens`）；`accept_tokens` 提交已采样 token 并推进状态；`rollback` 在临时推进后撤回（`grammar_bitmask` 填充时对草稿做模拟推进，最后 `grammar.rollback(state_advancements)`，见 `__init__.py:443-477`）。实现自定义 grammar 后端时，这三个方法的语义必须自洽，否则 bitmask 与状态会漂移。
- **`reasoning parser` 与 `constraint_start`**：`_get_constraint_bounds()` 为带思考过程的模型划出约束起点：在 reasoning 结束前，grammar 不限制自由文本；遇到 reasoning 结束 token 时，`_masked_reasoning_ends()` 会屏蔽某些「不能作为内容起始」的 token（`__init__.py:215-320` 附近的注释与逻辑）。这是 0.35.0 把结构化输出与 reasoning 模型结合的关键细节。

## 动手练习

1. **验证槽位复用与批量映射**：给 `17_logits_processor_demo.py` 增加一个纯 torch 测试：构造 `max_num_reqs=2` 的槽位表，用 `add_request(0, params_with_ban)` 设置请求 A，再 `add_request(1, params_without_ban)` 设置请求 B；然后模拟请求 A 结束、槽位 0 被复用给一个无 `ban_token` 的请求 C。断言槽位 0 的 ban 状态被重置为 `-1`，且 `apply()` 只修改对应请求的行。若把 `add_request` 里的 `else` 分支删掉，观察哪一行被错误置为 `-inf`。
2. **手写一个小 grammar bitmask 生成器**：设词表 8 个符号 `{`、`}`、`"`、`:`、`,`、`0`、`1`、`a`，设计 4 个状态：初始只允许 `{`、key 只允许 `a`、冒号后只允许 `0/1`、结束只允许 `}`。每一步生成允许集合 → 打包成 int32 → 用脚本里的 `unpack_bitmask` 与 `apply_grammar_bitmask` 应用到 logits，连续采样若干 token，断言不会采到集合外 token。再把允许集合故意设为空，复现 `NaN`/`RuntimeError` 并给出守卫。
3. **对比三种约束强度**：用纯 torch 在同一组 logits 上分别应用 `logit_bias[t]=-100`、`allowed_token_ids`、`grammar bitmask`（两种不同允许集合），打印 softmax 概率并解释为什么 `-100` 下该 token 概率不是严格 0，而 `-inf` 下是 0。再扩展：按上文 F 节命令（含 `LD_PRELOAD`、`TRITON_DEFAULT_BACKEND=cpu`、单实例、跑完即退）调用真实 CPU 引擎一次，比较 `SamplingParams(allowed_token_ids=[...])` 与自定义 processor 禁选同一 token 的 greedy 输出是否一致；本机引擎加载约数十秒，共享机器上只跑一次。

## 本章重点整理

- **约束解码机制**：grammar 维护当前允许的 token 集合；bitmask 每 32 个 token 打包成一个 int32，1 表示允许；worker 把 0 位对应的 logits 置 `-inf`，从而让非法 token 的 softmax 概率严格为 0。
- **0.35.0 请求侧**：`StructuredOutputsParams` 的 `json/regex/choice/grammar/json_object/structural_tag` 互斥且至少一个；`SamplingParams` 有 `structured_outputs`、`logit_bias`、`allowed_token_ids`、`extra_args`、`bad_words`，**没有** `logits_processors`。
- **三种 grammar 后端**：`xgrammar`、`guidance`、`outlines`，默认 `auto`；`lm-format-enforcer` 已在 0.35.0 移除；正则使用 Rust 风格语法。
- **异步编译状态**：带 `structured_outputs` 的 `Request` 初始为 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`；`grammar_init()` 提交 Future；scheduler 在 grammar 未就绪时跳过，就绪后转 `WAITING`，异常则 `FINISHED_ERROR`。`external_launcher` 禁用异步编译。
- **bitmask 链路**：`Scheduler.get_grammar_bitmask()` 只收集非 prefill chunk 的结构化请求 → `StructuredOutputManager.grammar_bitmask()` 按 `mask_stride = K + 1`（diffusion 除外）布局并填充 → `CPUStructuredOutputsWorker.apply_grammar_bitmask()`（或 GPU Triton kernel）解包并 `masked_fill_(~allowed, -inf)`。
- **自定义 processor**：引擎级加载（`LLM(logits_processors=[...])` / FQCN / entry point），V2 接口含 `add_request`、`apply_staged_writes`、`apply`、`validate_params`；slots 复用必须完整重置；一行 logits 不等于一个请求，需用 `ctx.expanded_idx_mapping`；采样管线顺序为 bias → penalties → bad_words → custom，且都在温度/top-k/top-p 之前。
- **边界与失败**：整行全禁导致 `softmax` 全 `NaN` 与 `multinomial` `RuntimeError`；grammar 拒绝已采样 token 会打日志并 `FINISHED_ERROR`；`trim_spec_tokens()` 处理投机解码的 `-1` padding 与非法草稿；本机 GPU kernel 与三后端性能未实测，标 `guided`。

## 自我检核

- [ ] 不看源码，画出 `StructuredOutputsParams` 在一个请求上从提交到第一次采样的状态流转，并标出 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` 的三条分支（未就绪/异常/就绪）。
- [ ] 32 位 bitmask 中，token 73 的允许位在哪个 word、哪一位？给一个 `allowed` 集合，手算出它的 int32 十六进制值。
- [ ] 为什么 worker 用 `masked_fill_(~allowed, -torch.inf)` 而不是乘 0？整行全为 `-inf` 时哪一行代码会报什么错？
- [ ] 0.35.0 的自定义 logits processor 如何加载、如何接收每请求参数？`SamplingParams` 里哪些字段与它相关、哪个字段容易记错？
- [ ] `LogitsContext.expanded_idx_mapping` 为什么在投机解码下必须用？`add_request()` 返回 `False` 的请求还会出现在 `apply()` 的 logits 中吗？
- [ ] `grammar_bitmask()` 的 `mask_stride` 在普通请求、K=3 投机解码、diffusion 模型下分别是多少？为什么 `strip_speculative_padding()` 必须出现在 grammar 校验之前？
- [ ] 采样器内置管线顺序是 bias → penalties → bad_words → custom，为什么 bias 与 penalties 不能交换？`apply()` 看到的是温度缩放前还是缩放后的 logits？
- [ ] 哪些路径在本机没有实测？请列出至少三项，并说明它们分别需要什么环境才能验证。

## 延伸阅读

1. **vLLM v0.35.0 Structured Outputs 文档**  
   读哪里：<https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/structured_outputs.md>。学什么：OpenAI 兼容 API 的 `structured_outputs` 各字段用法、`json`/`regex`/`choice`/`grammar` 示例、后端选择与 0.35.0 移除 `lm-format-enforcer` 的迁移说明。前提：先读本章「声明式约束」与「对比与取舍」。

2. **vLLM v0.35.0 Custom Logits Processors 文档**  
   读哪里：<https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/custom_logitsprocs.md>。学什么：V2 接口的完整契约、FQCN/entry point/类对象三种加载方式、批粒度 `apply()`、槽位复用与 `SamplingParams.extra_args`。前提：读过本章「自定义 logits processor」；注意文档明确说明接口仍在演进。

3. **vLLM v0.35.0 `StructuredOutputManager` 源码**  
   读哪里：<https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/structured_output/__init__.py>。学什么：`grammar_init()` 的异步 Future、`grammar_bitmask()` 的 `mask_stride` 与多行布局、`trim_spec_tokens()`、`accept_tokens()` 与 reasoning parser 的 `constraint_start`。前提：先读本章「底层机制」五节，再按源码行号跳读。

4. **XGrammar 项目（mlc-ai/xgrammar）**  
   读哪里：<https://github.com/mlc-ai/xgrammar>。学什么：grammar 编译、`GrammarMatcher` 状态机、bitmask 填充与 Triton kernel 的上游实现；其中 `apply_token_bitmask_inplace_triton.py` 是 vLLM GPU kernel 注释引用的来源。前提：读过本章 `grammar_bitmask` 与 `apply_grammar_bitmask` 两节；需要 GPU 才能运行其 CUDA 路径。

→ [练习 C — mini-VLLM 调度器](./practice-c-mini-vllm-scheduler.md)
