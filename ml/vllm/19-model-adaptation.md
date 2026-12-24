# Ch 19 — 模型适配层：注册表、接口与权重映射

> **目标**：看懂 vLLM 如何把一个 Hugging Face 架构名（例如 `OPTForCausalLM`、`Qwen3ForCausalLM`）解析成可调用的模型类，模型类必须满足哪些接口，`load_weights` 如何借助 `WeightsMapper` 与 `AutoWeightsLoader` 把 HF 权重名改成 vLLM 的融合权重名；并能写一个最小 `nn.Module` 完成注册、加载与一次前向。

> **环境**：vLLM 0.35.0（V1 引擎，V0 已弃用），Linux x86_64 CPU 后端。本章的注册表与权重映射实测来自 `ml/vllm/code/19_registry_probe.py`，只导入类、不加载真实模型权重，也不占用 GPU。涉及 CUDA/多卡并行加载的路径标 `guided`。

> 如果你对 `nn.Module` 的前向与参数命名还不熟，先看 [ml/pytorch](../pytorch/README.md)；如果想先理解 runner 怎么把 `input_ids/positions` 交给模型，回看 [Ch 18 — ModelRunner 与输入张量](./18-model-runner-inputs.md) 的「`execute_model`」小节。

## 为什么需要这个？

在 Hugging Face 生态里，模型是一组 `modeling_*.py` 文件，每个架构有自己的类名、层命名与 `forward` 约定。vLLM 支持数百个架构，但它不能把每个模型的内部实现原样搬进来：它需要统一的初始化方式、统一的输入约定、统一的权重加载入口，还要能把 Q/K/V 这类分立的投影融成一次 GEMM，把权重按张量并行（tensor parallelism, TP）切到不同卡上。

模型适配层（model adaptation layer）因此分成四件事：

1. **注册（registration）**：从 `config.architectures` 里的字符串找到模型类。入口是 `ModelRegistry`（`vllm/model_executor/models/registry.py:1674`）。
2. **接口（interface）**：模型类必须提供 `embed_input_ids`、`forward(input_ids, positions, ...)`、`compute_logits` 等方法，以及可选的 LoRA、流水线并行（pipeline parallelism, PP）能力。接口定义在 `vllm/model_executor/models/interfaces_base.py` 与 `interfaces.py`。
3. **权重名映射（weight name mapping）**：HF checkpoint 里是 `q_proj`、`k_proj`、`v_proj`，vLLM 模型里可能是融合后的 `qkv_proj`。`WeightsMapper`（`vllm/model_executor/models/utils.py:53`）负责名字改写与分片标记。
4. **权重加载（weight loading）**：`AutoWeightsLoader`（`utils.py:229`）按映射后的名字遍历模块树，调用各子模块的 `load_weights` 或 `weight_loader`，把张量写进参数。

这一层与哪些内容划清边界：

- 它 **不关心** 调度器为什么选中了某个请求；那是 Ch 13 与 Ch 18 的内容。
- 它 **不关心** attention kernel 的具体实现；`Attention` 层内部会转发给 backend，见 Ch 20。
- 它 **不负责** 从磁盘下载或解析 safetensors；那是 model loader 与权重文件格式的工作。本章重点是“类被注册后，接口与权重名如何对齐”。

历史背景：早期 vLLM 为每个主流架构写一份原生实现（`vllm/model_executor/models/llama.py`、`opt.py`、`qwen3.py` 等），性能可控但维护面大。0.35.0 引入了一条通用路径 `vllm/model_executor/models/transformers/`，把 Hugging Face 的模型实现包成 vLLM 模型。一个容易踩的版本差异是：**0.35.0 里 `LlamaForCausalLM` 的默认注册项指向 `TransformersForCausalLM`（`registry.py:810`），而 `llama.py:461` 的原生 `LlamaForCausalLM` 仍然存在**。本章会同时讲两者，避免把“文件里有这个类”等同于“默认运行这个类”。

## 先建立直觉

把适配层想成一个“插头转换器”：

```
HF config.architectures = ["Qwen3ForCausalLM"]
        │
        ▼
ModelRegistry.models["Qwen3ForCausalLM"]  →  _LazyRegisteredModel(qwen3, Qwen3ForCausalLM)
        │  load_model_cls()（按需 import）
        ▼
Qwen3ForCausalLM  ── 检查接口 ──► is_vllm_model / is_text_generation_model / supports_lora / supports_pp
        │  __init__(vllm_config, prefix)
        ▼
Qwen3ForCausalLM 实例
        │  load_weights(HF checkpoint generator)
        │       ├─ WeightsMapper：q_proj → qkv_proj(discriminator="q")
        │       └─ AutoWeightsLoader：递归到 Qwen3Model / 各层 / 各 Linear
        ▼
forward(input_ids, positions, intermediate_tensors, inputs_embeds) → hidden_states
        │
        ▼
compute_logits(hidden_states) → logits
```

这里有三个不同的“身份”，读源码时不要混：

- **架构名**：`Qwen3ForCausalLM`，来自模型 config，是注册表的 key。
- **实现类**：`vllm.model_executor.models.qwen3.Qwen3ForCausalLM`，是注册表 value 指向的 Python 类。
- **模块前缀**：`model.layers.0.self_attn` 这类权重名前缀，决定参数在 `state_dict` 里的位置；它必须与 checkpoint 经过映射后的名字一致。

适配层不要求所有模型继承某个基类。`VllmModel` 是一个 `Protocol`（`vllm/model_executor/models/interfaces_base.py:41`），vLLM 用结构检查判断一个类是否满足要求。这样做的好处是：模型可以继承 `nn.Module` 并按自己喜好组织内部层次，只要对外接口满足协议就能被 runner 调用。代价是错误可能要到运行期或检查时才发现，所以 vLLM 提供了 `is_vllm_model` 这类检查函数，在注册与加载阶段发出警告。

## 注册表：从 architecture 字符串到类

`ModelRegistry` 是一个 `_ModelRegistry` 实例（`registry.py:1674`），内部 `models` 字典把架构名映射到 `_BaseRegisteredModel`（`registry.py:1076`）的具体实现。0.35.0 的注册表由 `_VLLM_MODELS` 聚合而来（`registry.py:903`）：

```python
_VLLM_MODELS = {
    **_TEXT_GENERATION_MODELS,
    **_EMBEDDING_MODELS,
    **_LATE_INTERACTION_MODELS,
    **_REWARD_MODELS,
    **_TOKEN_CLASSIFICATION_MODELS,
    **_SEQUENCE_CLASSIFICATION_MODELS,
    **_MULTIMODAL_MODELS,
    **_SPECULATIVE_DECODING_MODELS,
    **_TRANSFORMERS_SUPPORTED_MODELS,
    **_TRANSFORMERS_BACKEND_MODELS,
}
```

`_TEXT_GENERATION_MODELS` 从 `registry.py:75` 开始，`_TRANSFORMERS_SUPPORTED_MODELS` 从 `:791` 开始。`OPTForCausalLM` 的项在 `:196`，`Qwen3ForCausalLM` 在 `:204`，`LlamaForCausalLM` 在 `_TRANSFORMERS_SUPPORTED_MODELS` 的 `:810`。注册表在模块导入时把每个 `(mod_relname, cls_name)` 包装成 `_LazyRegisteredModel`（`registry.py:1674-1682`），而不是立刻 `import` 所有模型模块。

懒注册（lazy registration）的直接动机写在 `register_model` 的文档字符串里（`registry.py:1302-1315`）：模型模块可能间接初始化 CUDA，若在父进程提前导入，fork 出的 worker 子进程会报 `RuntimeError: Cannot re-initialize CUDA in forked subprocess`。所以“注册一个类”和“加载一个类”是两步：

- `ModelRegistry.models[arch]` 只拿得到 `_LazyRegisteredModel`，它存着 `module_name` 与 `class_name`；
- `entry.load_model_cls()` 才真正调用 `resolve_obj_by_qualname` 导入模块并取出类。

执行 `19_registry_probe.py`，本机真实输出（节选）：

```text
== registry entries ==
OPTForCausalLM: entry=_LazyRegisteredModel
  module=vllm.model_executor.models.opt class=OPTForCausalLM
  loaded=vllm.model_executor.models.opt.OPTForCausalLM
  is_vllm_model=True is_text_generation_model=True supports_lora=True supports_pp=True embed_input_ids=True get_input_embeddings=False
  info=_ModelInfo arch=OPTForCausalLM text_gen=True lora=True pp=True
LlamaForCausalLM: entry=_LazyRegisteredModel
  module=vllm.model_executor.models.transformers class=TransformersForCausalLM
  loaded=vllm.model_executor.models.transformers.TransformersForCausalLM
  is_vllm_model=True is_text_generation_model=True supports_lora=True supports_pp=True embed_input_ids=True get_input_embeddings=False
  info=_ModelInfo arch=TransformersForCausalLM text_gen=True lora=True pp=True
Qwen3ForCausalLM: entry=_LazyRegisteredModel
  module=vllm.model_executor.models.qwen3 class=Qwen3ForCausalLM
  loaded=vllm.model_executor.models.qwen3.Qwen3ForCausalLM
  is_vllm_model=True is_text_generation_model=True supports_lora=True supports_pp=True embed_input_ids=True get_input_embeddings=False
  info=_ModelInfo arch=Qwen3ForCausalLM text_gen=True lora=True pp=True
```

这段输出包含几个关键事实：

- 三个条目都是 `_LazyRegisteredModel`，而不是已经加载的类。
- `LlamaForCausalLM` 解析到 `transformers` 模块的 `TransformersForCausalLM`，不是 `llama.py` 的同名类。
- 三个类的接口检查全为 `True`；`get_input_embeddings` 全为 `False`。后一点下面专门解释。
- `inspect_model_cls()` 返回 `_ModelInfo`，其中 `architecture` 字段是**实际实现类的类名**；对 `LlamaForCausalLM` 来说它是 `TransformersForCausalLM`，不是注册 key 名。

`_ModelInfo` 定义在 `registry.py:1000`，`from_model_cls` 在 `:1031`。它把一个模型类的接口能力一次性采集起来：`is_text_generation_model`、`supports_lora`、`supports_pp`、`is_hybrid`、`supports_multimodal` 等。采集结果会缓存到磁盘（`VLLM_CACHE_ROOT/modelinfos` 下的 JSON），并用模块内容 hash 做失效判断（`_LazyRegisteredModel._load_modelinfo_from_cache` 与 `_get_modelinfo_module_hash`）。这样下一进程不必重复 import 大模块就能回答“这个架构是不是生成模型”。

`inspect_model_cls` 与 `resolve_model_cls` 是注册表的两个主查询入口：

- `inspect_model_cls(architectures, model_config)`（`registry.py:1508`）返回 `(_ModelInfo, arch)`，用于回答能力问题。它处理 `model_config.model_impl`（`auto` / `transformers` / `terratorch`）以及 `convert_type`，在找不到本地实现时尝试回退到 transformers 实现。
- `resolve_model_cls(architectures, model_config)`（`registry.py:1561`）返回 `(model_cls, arch)`，用于真正实例化。它按同一套 fallback 规则找到类。

两个函数的 lookup 顺序值得记住（以 `model_impl="auto"` 为例）：

1. 如果 `architectures` 里所有名字都不在注册表中，且 `convert_type` 是 `none`，先尝试 `_try_resolve_transformers`；
2. 依次遍历 `architectures`，经 `_normalize_arch` 后尝试 `_try_load_model_cls`；
3. 若仍未命中，再次尝试 transformers 回退；
4. 都没有则 `_raise_for_unsupported`，把支持列表与建议写进错误信息。

在调试“为什么我这个架构加载失败”时，先打印 `ModelRegistry.get_supported_archs()`（`registry.py:1277`），确认架构名拼写与版本；再看 `model_config.model_impl` 是否被强制成 `transformers` 或 `auto`。

## 接口：模型必须提供什么

vLLM 对模型的最小要求集中在 `VllmModel` 协议（`interfaces_base.py:41-61`）：

```python
class VllmModel(Protocol):
    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None: ...
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor: ...
    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor: ...
    def is_unused_checkpoint_weight(self, name: str) -> bool:
        return False
```

实际检查在 `interfaces_base.py:64-98`：

- `__init__` 必须接受关键字参数 `vllm_config`（`_check_vllm_model_init`）；
- 必须可调用 `embed_input_ids`；
- `forward` 必须接受 `input_ids` 与 `positions` 两个关键字参数（`_check_vllm_model_forward`）；
- `is_unused_checkpoint_weight` 是可选的，不定义时协议给默认返回 `False`。

文本生成模型要求再多一个方法：`compute_logits(hidden_states)` 返回 vocab 维度的 logits，或返回 `None`（当 TP rank > 0 时由别的 rank 算）。`is_text_generation_model`（`interfaces_base.py:131-149`）在 `is_vllm_model` 为真的基础上再检查 `compute_logits` 可调用。

这里最容易踩的是 `embed_input_ids` 与 Hugging Face 常见方法 `get_input_embeddings` 的区别：

- **vLLM 的接口是 `embed_input_ids(input_ids) -> hidden_states`**：输入 token id，输出 embedding 张量。它在 `VllmModel` 协议里是必需方法。
- **HF 的 `get_input_embeddings()` 通常返回一个 `nn.Module`**（例如 `nn.Embedding`），调用者再 `module(input_ids)`。它不是 vLLM 的模型接口。
- 本章探针的真实输出显示：OPT、Llama（registry 目标与原生类）、Qwen3 全部满足 `embed_input_ids=True`、`get_input_embeddings=False`。某些 HF 适配器或多模态 backbone 内部会实现 `get_input_embeddings` 供内部使用，但 vLLM 检查的是 `embed_input_ids`。

多模态与并行能力通过 `interfaces.py` 里的协议表达：

- `SupportsLoRA`（`interfaces.py:766`）：声明 `supports_lora: ClassVar[Literal[True]] = True`，并约定 `packed_modules_mapping`、`embedding_modules` 等属性。`supports_lora(model)`（`interfaces.py:806`）检查这些属性；如果模型把 `supports_lora` 设为 `True` 但缺属性，会发出警告。
- `SupportsPP`（`interfaces.py:854`）：声明 `supports_pp: ClassVar[Literal[True]] = True`，并要求能构造、接收 `IntermediateTensors`。`supports_pp(model)`（`interfaces.py:910`）检查约定属性。
- 还有 `SupportsMultiModal`、`SupportsQuant`、`HasInnerState` 等；它们都是可选能力标记，不会让不相关的模型失败。

因此，`supports_lora=True`、`supports_pp=True` 这类布尔值并不是“模型有没有某个方法”这么简单，而是“它是否声明并满足了一组协议属性”。本章探针里 `OPTForCausalLM`、`LlamaForCausalLM`、`Qwen3ForCausalLM` 都声明了 LoRA 与 PP 支持，所以四个检查全为 `True`；而我们的 `ToyCausalLM` 没有声明这两项，输出里 `supports_lora=False`、`supports_pp=False`，但仍然是合法的 `is_vllm_model=True`、`is_text_generation_model=True`。这说明 LoRA 与 PP 是**可选能力**，不是所有模型的门槛。

## 三个真实类：Llama、Qwen3 与 OPT 的结构

三个模型共享同一种骨架：embedding → N 个 decoder layer → final norm → lm_head。差异主要在 attention 细节与命名。0.35.0 的源码位置如下：

| 模型 | 基础模型类 | CausalLM 包装类 | 关键差异 | 源码 |
|---|---|---|---|---|
| Llama | `LlamaModel` | `LlamaForCausalLM` | 标准 GQA + RoPE；MLP 用 `gate_proj`/`up_proj`/`down_proj` | `llama.py:347`、`:461` |
| Qwen3 | `Qwen3Model` | `Qwen3ForCausalLM` | attention 可选 `qk_norm`（q/k RMSNorm）再进 RoPE；其余同 GQA 结构 | `qwen3.py:325`、`:439` |
| OPT | `OPTDecoder` | `OPTForCausalLM` | HF 权重前缀有 `decoder.`，vLLM 映射为 `model.decoder.`；q/k/v 融合 | `opt.py:199`、`:331` |

先看 Llama 的层级。`LlamaAttention` 在 `llama.py:125`，`forward` 在 `:224`：

```python
def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    qkv, _ = self.qkv_proj(hidden_states)
    q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
    q, k = self.rotary_emb(positions, q, k)
    attn_output = self.attn(q, k, v)
    output, _ = self.o_proj(attn_output)
    return output
```

注意：输入已经是融合好的 `qkv_proj`，不是 HF 的 `q_proj`/`k_proj`/`v_proj`。`self.attn` 是 vLLM 的 `Attention` 层，它把 Q/K/V 与 KV cache、attention backend 对接（见 Ch 20）。`LlamaMLP` 在 `:82`，用 `gate_up_proj` 融合了 `gate_proj` 与 `up_proj`。`LlamaDecoderLayer`（`:251`）把 attention 与 MLP 包成一层，`LlamaModel`（`:347`）负责 embedding、层循环、final norm 与 PP 的起止层切分。

Qwen3 在 `qwen3.py:133` 的 `Qwen3Attention` 中多了一步 `qk_norm`（`:217-231`）：

```python
qkv, _ = self.qkv_proj(hidden_states)
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
if self.qk_norm:
    q_by_head = self.q_norm(q.view(*q.shape[:-1], -1, self.head_dim))
    q = q_by_head.view(q.shape)
    k_by_head = self.k_norm(k.view(*k.shape[:-1], -1, self.head_dim))
    k = k_by_head.view(k.shape)
q, k = self.rotary_emb(positions, q, k)
attn_output = self.attn(q, k, v)
```

也就是说，Qwen3 的 `q_norm`/`k_norm` 是逐 head 对 q/k 做 RMSNorm，再交给 RoPE 与 attention。适配层不会替你添加这个逻辑：模型类内部必须实现它，权重加载器则必须能从 checkpoint 找到 `q_norm.weight`、`k_norm.weight`。两者是不同的职责。

OPT 的 `OPTForCausalLM`（`opt.py:331`）继承 `nn.Module, SupportsPP, SupportsLoRA`，它的 `load_weights`（`:390`）用 `AutoWeightsLoader(self).load_weights(weights, mapper=self.hf_to_vllm_mapper)`。它的 mapper 在 `:332-342` 同时处理前缀与融合：

```python
hf_to_vllm_mapper = WeightsMapper(
    orig_to_new_stacked={
        ".q_proj": (".qkv_proj", "q"),
        ".k_proj": (".qkv_proj", "k"),
        ".v_proj": (".qkv_proj", "v"),
    },
    orig_to_new_prefix={"decoder.": "model.decoder."},
)
```

这段 mapping 说明：HF `opt` checkpoint 的 `decoder.layers.0.self_attn.q_proj.weight` 先被前缀规则改成 `model.decoder.layers.0.self_attn.q_proj.weight`，再按 stacked 规则改成 `model.decoder.layers.0.self_attn.qkv_proj.weight`，并带上 `shard_id="q"`。下一节会看到 `WeightsMapper` 的字段顺序为什么让这两步按这个顺序发生。

## 权重映射：`WeightsMapper` 与 `AutoWeightsLoader`

### 为什么要改权重名

HF checkpoint 通常把 Q/K/V 存成三个独立矩阵、把 MLP 的 gate/up 存成两个独立矩阵；vLLM 把它们融合成 `qkv_proj` 与 `gate_up_proj`：

- QKV 融合后，一次 GEMM 同时算出 q、k、v，对 GPU 的矩阵乘形状更友好，也便于 TP 时按 head 切分。
- gate/up 融合后，SwiGLU 类 MLP 一次 GEMM 算出两半，减少 kernel launch 与中间张量。

融合意味着 vLLM 模块里的参数名与 HF 权重名不再一一对应。`WeightsMapper` 的职责是：

1. 收到 HF 名字（如 `model.layers.0.self_attn.q_proj.weight`）；
2. 找到要把它送到哪个 vLLM 参数（`model.layers.0.self_attn.qkv_proj.weight`）；
3. 附带 `shard_id`（`"q"`、`"k"`、`"v"` 或 0/1），让目标参数的 `weight_loader` 知道该写融合矩阵的哪一块。

### `WeightsMapper` 的应用顺序

`WeightsMapper` 定义在 `vllm/model_executor/models/utils.py:53`，字段按声明顺序应用（类文档字符串与 `_map_name_with_shard` 在 `utils.py:119-177`）：

1. `weights_transforms`：在名字映射之前对权重流做整体变换；
2. `orig_to_new_renaming`：精确改名规则；
3. `orig_to_new_regex`：正则替换；
4. `orig_to_new_substr`：子串替换；
5. `orig_to_new_prefix`：前缀替换；
6. `orig_to_new_suffix`：后缀替换；
7. `orig_to_new_stacked`：最后应用，因为它需要看到最终的 vLLM 名字。

注意第 7 步在最后：`orig_to_new_stacked` 通常写的是 `.q_proj` 这样的子串，若前缀改名先发生，输入名已经变成 `model.decoder...`，再匹配 `.q_proj` 仍然成立，于是最终名字是 `model.decoder...qkv_proj`。这与 OPT 的 mapper 字段顺序一致。

`_map_name_with_shard` 返回 `(new_name, shard_id)`；`apply`（`utils.py:157`）负责把单个 `(name, tensor)` 变成 `(new_name, tensor)`，并在有 `shard_id` 时给张量设置 `tensor.shard_id` 属性。源码注释说明：如果 `shard_id` 是一个列表，会为每个分片生成独立的张量对象（额外分片用 `detach` 别名），这样同一个名字可以同时加载多个分片。绝大多数单分片场景（如 `q_proj` 只对应 `"q"`）只产出一个张量。

执行探针的权重映射部分，本机真实输出：

```text
== stacked weight mapping ==
[Llama (native class)]
  model.layers.0.self_attn.q_proj.weight -> model.layers.0.self_attn.qkv_proj.weight shard_id=q
  model.layers.0.self_attn.k_proj.weight -> model.layers.0.self_attn.qkv_proj.weight shard_id=k
  model.layers.0.self_attn.v_proj.weight -> model.layers.0.self_attn.qkv_proj.weight shard_id=v
  model.layers.0.mlp.gate_proj.weight -> model.layers.0.mlp.gate_up_proj.weight shard_id=0
  model.layers.0.mlp.up_proj.weight -> model.layers.0.mlp.gate_up_proj.weight shard_id=1
  model.layers.0.mlp.down_proj.weight -> model.layers.0.mlp.down_proj.weight shard_id=None
[Qwen3]
  ... （与 Llama 相同：q/k/v -> qkv_proj，gate/up -> gate_up_proj）
[OPT prefix + stacked]
  decoder.embed_tokens.weight -> model.decoder.embed_tokens.weight shard_id=None
  decoder.layers.0.self_attn.q_proj.weight -> model.decoder.layers.0.self_attn.qkv_proj.weight shard_id=q
```

`down_proj` 保持原名、`shard_id=None`，说明它不在融合规则里；这提醒我们：映射是“按规则改写”，不是“把整个模型的所有参数都改名”。

Llama 与 Qwen3 的 mapper 都定义在各自的 `Model` 类上（`llama.py:348-357`、`qwen3.py:326-335`），内容相同；它们的 `LlamaForCausalLM` / `Qwen3ForCausalLM` 通过 `hf_to_vllm_mapper = LlamaModel.hf_to_vllm_mapper`（`llama.py:470`、`qwen3.py:448`）复用。这样把映射规则放在基础模型层，包装层只引用。

### `AutoWeightsLoader` 如何应用与递归

`AutoWeightsLoader` 在 `utils.py:229`。它的 `load_weights` 方法（`utils.py:460`）做这些事：

1. 把 `.bias` 加入忽略后缀（兼容 GPTQ 等带 bias 的 checkpoint）；
2. 如果模块有 `quant_config`，把量化相关的 weight mapper 与忽略后缀合并进来；
3. 合并 `REMOVE_UNUSED_ROTARY_EMBEDS_MAPPER`，删除 `rotary_emb.inv_freq` 这类旧 checkpoint 里的缓存项；
4. 调用 `mapper.apply(weights)`，把 HF 权重流变成 vLLM 名字；
5. 过滤掉被 tied embedding（共享权重的 embedding 与 lm_head）重复覆盖的参数；
6. `_load_module` 递归遍历模块树：如果子模块有 `load_weights` 方法，就把该子树的权重交给它；否则按参数名匹配调用 `_load_param`，让参数自己的 `weight_loader` 处理张量。

`_load_module`（`utils.py:387-458`）里有一个容易忽略的逻辑：当它发现子模块定义了 `load_weights`，递归交给子模块处理，并把子模块返回的已加载名字汇总回去。这就是为什么 `LlamaForCausalLM.load_weights`（`llama.py:556-558`）只是：

```python
def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
    loader = AutoWeightsLoader(self)
    return loader.load_weights(weights)
```

它没有传 `mapper`；`AutoWeightsLoader` 会递归到 `self.model`（`LlamaModel`），并把 `weights` 流继续传下去；`LlamaModel.load_weights`（`llama.py:456-458`）才调用：

```python
loader = AutoWeightsLoader(self)
return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
```

表面上看外层没做映射，实际是内层做的。这个分层在 OPT 上不同：`OPTForCausalLM` 自己在顶层传 mapper（`opt.py:390-392`），因为 OPT 的 CausalLM 层直接持有 decoder，需要前缀 `decoder. -> model.decoder.` 在顶层先改掉。读不同模型时，先确认 mapper 在哪一层生效，再判断权重名会不会重复加前缀。

如果映射后出现模块树里不存在的名字，`_load_module` 会抛出带可用参数列表的 `ValueError`。真实失败输出会出现在下一节的最小骨架示例里。

## 最小骨架实测：注册、加载、前向

`ml/vllm/code/19_registry_probe.py` 里定义了一个 `ToyCausalLM`，它满足 vLLM 文本生成模型的最小接口，并演示“注册一个外部类→查接口→加载权重→前向”。核心代码（脚本内完整版本）：

```python
class ToyCausalLM(nn.Module):
    def __init__(self, *, vllm_config=None, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.prefix = prefix
        self.embed = nn.Embedding(16, 8)
        self.proj = nn.Linear(8, 16, bias=False)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed(input_ids)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden = self.embed_input_ids(input_ids)
        return hidden + positions.to(hidden.dtype).unsqueeze(-1) * 0.0

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden_states)
```

关键点：

- `__init__` 接受关键字 `vllm_config` 与 `prefix`，满足 `_check_vllm_model_init`。
- `embed_input_ids` 把 token id 变成 `[tokens, hidden]` 的 hidden states。
- `forward` 接收 `input_ids` 与 `positions`；真实模型的 `forward` 还接收 `intermediate_tensors`、`inputs_embeds` 等可选参数，但最小协议只强制这两个关键字。
- `compute_logits` 返回 `[tokens, vocab]` 的 logits。
- 它没有继承 `SupportsLoRA` 或 `SupportsPP`，所以 `supports_lora=False`、`supports_pp=False`；这不影响它成为合法的文本生成模型。

运行脚本的真实输出（玩具部分）：

```text
== toy model registration and weights ==
registered=__main__.ToyCausalLM
interface: is_vllm_model=True is_text_generation_model=True supports_lora=False supports_pp=False embed_input_ids=True get_input_embeddings=False
loaded=['embed.weight', 'proj.weight']
embed_sum=128.0 proj_sum=256.0
hidden.shape=(3, 8) logits.shape=(3, 16)
```

这段输出怎么读：

- `registered=__main__.ToyCausalLM`：注册的是脚本里直接传入的类；若用字符串 `"module:class"` 注册，entry 会是 `_LazyRegisteredModel`。
- `loaded=['embed.weight', 'proj.weight']`：checkpoint 里的 `gpt.embed.weight` 与 `gpt.proj.weight` 被 `WeightsMapper(orig_to_new_prefix={"gpt.": ""})` 改成了 `embed.weight` 与 `proj.weight`，`AutoWeightsLoader` 成功加载并返回已加载名字集合。
- `embed_sum=128.0`：`embed.weight` 全 1 张量，形状 `(16, 8)`，元素和 `16 * 8 * 1 = 128`；`proj_sum=256.0`：全 2 张量，形状 `(16, 8)`，元素和 `16 * 8 * 2 = 256`。这说明权重确实写进了参数，不只是名字匹配成功。
- `hidden.shape=(3, 8)`：`input_ids` 长度 3、hidden 维 8；`logits.shape=(3, 16)`：vocab 维 16。

失败例子同样来自真实运行：

```text
== failure examples ==
bad registration -> ValueError: Expected a string in the format `<module>:<class>`
wrong prefix -> ValueError: There is no module or parameter named 'model' in ToyCausalLM.
unknown architecture -> KeyError: 'NoSuchArch'
```

第一个错误来自 `register_model` 对字符串格式的校验（`registry.py:1329-1335`）：字符串必须是 `"<module>:<class>"`，不能是任意空格分隔或多段路径。第二个错误来自把前缀错写成 `{"gpt.": "model."}`：映射后名字变成 `model.embed.weight`，而 `ToyCausalLM` 下只有 `embed` 与 `proj`。原始异常还会列出可用参数集合；脚本只保留首句，避免 Python 集合的打印顺序随进程变化。第三个错误说明直接索引 `ModelRegistry.models[...]` 不走 `inspect_model_cls` 的友好回退；若要友好报错，应该调用 `resolve_model_cls` / `inspect_model_cls` 并传入有效的 `ModelConfig`。

生产模型与玩具骨架的差距在哪里？官方 `docs/contributing/model/basic.md` 给了完整要求：每个模块的构造函数要带 `prefix` 并逐层拼出唯一前缀（attention 层依赖它在 state 中注册算子、量化配置也按 prefix 匹配），模型要定义 `embed_input_ids`，attention 层要用 `Attention` 而不是自己写 kernel，量化/PP/多模态还需对应协议。玩具骨架只证明接口与权重加载路径，不能直接替代生产模型。

## 底层机制：为什么这样设计

### 懒注册与缓存：避免导入代价与 CUDA 初始化冲突

注册表把类路径存成字符串，把实际 import 推迟到 `load_model_cls()`。这带来三个结果：

1. 启动时只读配置、查架构，不需要把几百个 `modeling` 模块全部加载进内存；
2. 在 fork 出 worker 之前，父进程不会因导入某个模型而初始化 CUDA；
3. `inspect_model_cls` 可以用子进程采集 `_ModelInfo` 并缓存到磁盘，由模块内容 hash 判断缓存是否过期（`registry.py:1108-1220` 附近）。

代价是：第一次 `inspect_model_cls` 可能触发一次子进程冷启动，会有可感知的延迟；之后命中缓存会快很多。我们在探针里调用 `entry.inspect_model_cls()` 时，第一次可能耗时数秒，后续进程命中缓存就快。

### 协议检查而不是基类继承

vLLM 的模型类通常继承 `nn.Module`，再按能力混入 `SupportsLoRA`、`SupportsPP` 等协议类（它们也大多只是 `Protocol` 或标记类）。`is_vllm_model` 用 `getattr` 与 `inspect.signature` 做结构检查，而不是要求所有模型继承同一个基类。这样：

- 社区模型可以保留自己的类层次；
- 已经实现的 HF 模型可以通过适配器包一层就接进来；
- 错误信息可以在检查时指出具体缺哪个方法或关键字。

代价是静态类型检查不能完全替代运行期检查，所以 vLLM 在注册与加载阶段保留 `is_vllm_model`、`is_text_generation_model`、`supports_lora`、`supports_pp` 等函数，并在警告里点名缺失项。

### 融合权重与 `shard_id`

`WeightsMapper` 的 stacked 规则把 HF 的分立权重导向同一个 vLLM 融合参数，并给每个张量打上 `shard_id`。目标参数的 `weight_loader` 看到 `shard_id` 后，会把张量写到融合矩阵的对应切片。这样做的收益：

- 模型前向只需一次 `qkv_proj` GEMM，减少 launch 与中间读写；
- TP 时按 head 切分融合矩阵的逻辑更清楚（每个 shard 知道自己在 q/k/v 中的位置）；
- LoRA 的 `packed_modules_mapping`（例如 Llama 的 `{"qkv_proj": ["q_proj", "k_proj", "v_proj"]}`，`llama.py:472-477`）能根据融合模块反查原模块名，把 LoRA 适配器挂到对应融合层。

代价是名字映射必须与模型内部参数结构严格一致；映射错一个前缀，`AutoWeightsLoader` 会在加载时报“没有该模块或参数”。这也是为什么官方建议在 `Model` 层维护 `hf_to_vllm_mapper`，并在测试中覆盖加载路径。

### 顶层 mapper 与嵌套 mapper

Llama/Qwen3 把 mapper 放在 `LlamaModel`/`Qwen3Model` 层，外层 `ForCausalLM.load_weights` 不传 mapper；OPT 把 mapper 放在 `OPTForCausalLM` 层。两种写法都合法，但语义不同：

- 若外层传给 `AutoWeightsLoader` 的 mapper 会把前缀改掉，内层若有自己的 mapper，可能再次改名；
- 若外层不传 mapper，递归进入子模块时，子模块的 `load_weights` 会用自己的 mapper；这时外层不需要知道映射规则。

排查“权重名为什么被改了两次”时，沿着 `_load_module` 的递归路径看每一层传了什么 mapper 与 weights 流，比只看顶层 `load_weights` 更可靠。

## 对比与取舍

| 方案 | 优点 | 代价 | 适用场景 |
|---|---|---|---|
| 原生模型实现（`opt.py` / `qwen3.py` / `llama.py`） | 可深度定制融合算子、量化与并行；性能可控 | 每个架构要维护一份代码；新模型接入慢 | 主流模型、对吞吐/显存敏感的路径 |
| Transformers 通用适配（`models/transformers/`） | 复用 HF 实现；覆盖架构快 | 依赖 HF 实现细节，定制优化空间较小 | 长尾架构、快速支持新模型 |
| 直接注册类 vs 字符串懒注册 | 直接类简单；字符串可延迟 import，避免 CUDA fork 问题 | 字符串注册需要模块可导入；格式错误会报 ValueError | 插件/外部模型推荐字符串；进程内实验可用直接类 |
| 名字融合（stacked）vs 保留分立权重 | 融合后 GEMM 更少、TP 切分清晰 | 映射规则复杂，加载错误排查成本高 | 几乎所有 vLLM 原生模型 |
| 结构协议检查 vs 继承基类 | 模型类自由、易适配已有实现 | 需要运行期/静态检查兜底 | vLLM 当前的模型接口体系 |

0.35.0 的一个具体取舍值得记住：`LlamaForCausalLM` 默认走 Transformers 实现，但原生 `llama.py` 仍在仓库里，两条路径并存。这样既能让注册表复用通用 Transformers 适配路径，也保留原生实现供特定优化或兼容路径使用；具体缘由以版本发布说明与维护者文档为准。对读者来说，判断当前运行的是哪条路径，最可靠的依据是 `ModelRegistry.models[arch].load_model_cls()`，而不是文件名。

## 踩雷集锦

1. **错误直觉**：vLLM 模型要实现 `get_input_embeddings` 接口。**正确认识**：核心接口是 `embed_input_ids(input_ids) -> hidden_states`，定义在 `VllmModel` 协议并受 `is_vllm_model` 检查；探针里三个模型 `get_input_embeddings=False`、`embed_input_ids=True`。HF 的 `get_input_embeddings()` 返回模块，是另一套约定。

2. **错误直觉**：`LlamaForCausalLM` 的注册目标就是 `vllm.model_executor.models.llama.LlamaForCausalLM`。**正确认识**：在 0.35.0 中，注册项 `registry.py:810` 指向 `vllm.model_executor.models.transformers.TransformersForCausalLM`；`llama.py:461` 的原生类仍然存在，但不等于默认注册目标。判断走哪条路径，调用 `load_model_cls()` 看返回类的 `__module__`。

3. **错误直觉**：`LlamaForCausalLM.load_weights` 没传 mapper，所以加载时不会做名字映射。**正确认识**：`AutoWeightsLoader._load_module` 会递归到子模块，发现 `LlamaModel.load_weights` 后把权重流交给它；`LlamaModel.load_weights`（`llama.py:456-458`）才传入 `hf_to_vllm_mapper`。顶层不传 mapper 不代表整条链没有映射。

4. **错误直觉**：`WeightsMapper` 只是把字符串替换成另一个字符串。**正确认识**：它还给张量打 `shard_id`（例如 `q`/`k`/`v` 或 `0`/`1`），必要时为多分片复制张量对象。没有 `shard_id`，目标融合参数的 `weight_loader` 就不知道该把张量写到哪一段。

5. **错误直觉**：`AutoWeightsLoader` 只负责改名。**正确认识**：它还会忽略 `.bias`、移除 rotary 缓存权重、应用量化 mapper、跳过 tied embedding 的重复参数，并在名字不匹配时抛出带可用参数列表的 `ValueError`。这个错误信息比单纯的 AttributeError 更有诊断价值。

6. **错误直觉**：注册一个新模型只要把类写出来就行。**正确认识**：类要满足 `__init__(*, vllm_config, prefix)`、`embed_input_ids`、`forward(input_ids, positions)`、`compute_logits`；生产模型还要处理 `prefix`、量化、attention 层、LoRA/PP 等。官方 `docs/contributing/model/basic.md` 列了完整要求。

## 进阶：再往深一层

- **`_ModelInfo` 的完整字段**：读 `registry.py:1000-1075`。除了本章提到的几项，它还有 `is_hybrid`、`supports_multimodal`、`attn_type`、`has_inner_state` 等。`ModelConfig` 在初始化时会用这些信息决定 KV cache 管理策略、是否启用多模态处理器、是否支持 CUDA graph。
- **注册表的回退链**：读 `registry.py:1392-1507`（`_try_resolve_transformers`、`_normalize_arch`）与 `:1508-1663`（`inspect_model_cls`、`resolve_model_cls`）。当架构名不在本地表时，vLLM 会尝试把 HF 模型包装成 `TransformersForCausalLM`；`model_impl` 与 `convert_type` 会改变尝试顺序。
- **权重加载与量化**：`AutoWeightsLoader.load_weights`（`utils.py:460`）会把 `quant_config` 的 mapper 合并进来。量化的权重名可能带 `weight_scale`、`qweight` 等后缀，它们通过 `quant_config` 的规则映射到 vLLM 量化参数；这部分在 Ch 23 会展开。
- **TP 下的融合权重**：`shard_id` 只是第一步。真正写入时，`weight_loader` 会根据 TP rank、head 数把 `qkv_proj` 切成对应分片。`guided`：在有 2 卡以上的环境里加载一个 Llama/Qwen 模型，观察日志里每个 rank 的 `qkv_proj` 切片与 `load_weights` 完成信息；本机 CPU 单卡只能验证名字映射。
- **插件注册**：外部代码可以通过 `ModelRegistry.register_model("YourModel", "your_pkg:YourModel")` 在插件入口注册，不需要改 vLLM 源码。官方 `docs/contributing/model/registration.md` 给出了内置与 out-of-tree 两种路径；注意字符串格式是 `<module>:<class>`，且模块路径要能被 worker 子进程导入。

## 动手练习

1. 修改 `19_registry_probe.py` 的 `probe_registry`，增加 `Qwen2ForCausalLM`、`GPT2LMHeadModel` 查询。预测它们的 `module`/`class` 与四个接口布尔值，运行验证。提示：有的架构可能走 `_TRANSFORMERS_SUPPORTED_MODELS`，有的不在注册表，需要先确认。
2. 给 `ToyCausalLM` 增加 `q_proj`、`k_proj`、`v_proj` 三个 `nn.Linear`，再加一个融合的 `qkv_proj` 参数；写一个 `WeightsMapper` 把三个旧名字映射到 `qkv_proj` 并打印 `shard_id`。先不实现自定义 `weight_loader`，观察 `AutoWeightsLoader` 如何把张量交给目标参数，以及是否需要自己处理拼接。
3. 在脚本里删掉 `ToyCausalLM.forward` 的 `positions` 参数（改成 `def forward(self, input_ids)`），重新运行前检查 `is_vllm_model(ToyCausalLM)` 变成什么；观察日志里缺失关键字警告。恢复参数后再确认 `True`。
4. 故意把 `OPT` 的前缀映射改成 `{"dispatcher.": "model.decoder."}`，从 `MODEL_REGISTRY` 拿 OPT 的 mapper 做构造实验，预测 `decoder.` 开头的权重不会被改名，并设计一个会触发 `AutoWeightsLoader` “找不到模块”错误的输入。说明为什么错误信息里的可用参数集合能帮助你定位前缀问题。
5. 读 `LlamaForCausalLM`（`llama.py:461-559`）与 `Qwen3ForCausalLM`（`qwen3.py:439-520`），列出它们共同实现的方法与差异方法；重点解释 `packed_modules_mapping` 为什么同时出现在 `qkv_proj` 与 `gate_up_proj` 上。
6. `guided`：在有 GPU 的环境加载 `facebook/opt-125m`，打印 `type(llm.llm_engine.model_config.hf_config.architectures)` 与 `ModelRegistry.models[...].load_model_cls()` 的模块路径；再用 `model_impl="transformers"` 对比加载路径差异。CPU 环境不要伪造这一步的输出。

## 本章重点整理

- 模型适配层由注册、接口、权重映射、权重加载四部分组成；入口分别是 `ModelRegistry`、`VllmModel` 协议、`WeightsMapper`、`AutoWeightsLoader`。
- `ModelRegistry` 用 `_LazyRegisteredModel` 延迟 import，避免 CUDA fork 冲突；`inspect_model_cls` 采集 `_ModelInfo` 并可按模块 hash 缓存，`resolve_model_cls` 负责取实际类。
- 0.35.0 的 `LlamaForCausalLM` 默认注册目标是 `TransformersForCausalLM`（`registry.py:810`），原生 `llama.py:461` 仍在；判断实际实现要看 `load_model_cls()`。
- 核心接口是 `embed_input_ids(input_ids)`，不是 `get_input_embeddings()`；文本生成模型还需 `compute_logits`，forward 必须接受 `input_ids` 与 `positions`。
- `WeightsMapper` 按固定顺序应用规则，最后处理 `orig_to_new_stacked`；stacked 规则会设置 `shard_id` 来定位融合参数分片。
- `AutoWeightsLoader` 不只改名：它还处理忽略后缀、量化 mapper、rotary 缓存、tied embedding，并递归调用子模块的 `load_weights`。
- 最小可运行骨架需要 `__init__(*, vllm_config, prefix)`、`embed_input_ids`、`forward(input_ids, positions)`、`compute_logits`；玩具骨架不等于生产模型，生产模型还要处理 prefix、attention 层、量化与并行协议。

## 自我检核

- [ ] 不看笔记，能否说出把一个 HF 架构名解析到模型类的三步（注册项、`load_model_cls`、`inspect_model_cls`/`resolve_model_cls`），以及懒注册解决的具体问题？
- [ ] 为什么 `LlamaForCausalLM` 在 `registry.py` 里的目标与 `llama.py` 里的同名类不是同一个对象？你如何用一行代码确认当前环境实际加载哪一个？
- [ ] 用自己的话解释 `embed_input_ids` 与 HF `get_input_embeddings` 的区别；如果一个模型只实现了后者，`is_vllm_model` 会返回什么？
- [ ] 给定一条 HF 权重名 `model.layers.0.mlp.gate_proj.weight`，能否说出映射后的名字与 `shard_id`？如果 `shard_id` 丢失会发生什么？
- [ ] 为什么 `LlamaForCausalLM.load_weights` 没有传 mapper 仍然能正确加载？沿 `AutoWeightsLoader._load_module` 的递归路径解释。
- [ ] 面试式问题：如果一个新的开源模型不在 vLLM 0.35.0 的注册表里，你会怎样用 Transformers 后端或自定义插件接入？需要改哪些文件、怎么验证？

## 延伸阅读

- **[vLLM v0.35.0 — Basic Model](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/contributing/model/basic.md)**
  - **读哪里**：`1. Bring your model code`、`2. Make your code compatible with vLLM` 下的 `Initialization Code` 与 `Computation Code`。
  - **能学到什么 / 关联**：官方对 `prefix`、`embed_input_ids`、attention 层与模型结构的要求，正好补足本章玩具骨架与生产模型的差距。
  - **前提**：读过本章的接口与 `ToyCausalLM` 示例；知道 `nn.Module` 的基本写法。
- **[vLLM v0.35.0 — Registering a Model](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/contributing/model/registration.md)**
  - **读哪里**：`Built-in models` 与 `Out-of-tree models` 两节，特别是用字符串懒注册避免 CUDA fork 错误的提示。
  - **能学到什么 / 关联**：把本章 `ModelRegistry.register_model` 的两种参数形式与插件入口对应起来；也能看到为什么外部模型推荐 `"your_code:YourModel"` 字符串。
  - **前提**：知道 Python 模块导入与 fork 的基本概念；读过本章关于懒注册的动机。
- **[vLLM v0.35.0 — `vllm/model_executor/models/registry.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/registry.py)**
  - **读哪里**：`_TEXT_GENERATION_MODELS`（约 75 行）、`_TRANSFORMERS_SUPPORTED_MODELS`（约 791 行）、`_ModelInfo.from_model_cls`（约 1031 行）、`register_model`（约 1302 行）、`inspect_model_cls`（约 1508 行）、`resolve_model_cls`（约 1561 行）。
  - **能学到什么 / 关联**：本章所有注册与查询结论的源码出处；重点看 fallback 顺序与缓存逻辑。
  - **前提**：本机有 `.scratch/vllm-src-v0.35.0/` 或能访问 GitHub v0.35.0 tag。
- **[vLLM v0.35.0 — Plugin System](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/plugin_system.md)**
  - **读哪里**：模型注册相关的插件入口与加载流程。
  - **能学到什么 / 关联**：把 `register_model` 放回 vLLM 的通用插件机制；了解外部包如何在不改源码的情况下注册模型或调度策略。
  - **前提**：读过注册文档；知道 Python entry point 或插件发现的基本概念。
- **[`vllm/model_executor/models/utils.py`（GitHub v0.35.0）](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/utils.py)**
  - **读哪里**：`WeightsMapper`（约 53 行）与 `AutoWeightsLoader`（约 229 行），尤其是 `_load_module`（约 387 行）与 `load_weights`（约 460 行）。
  - **能学到什么 / 关联**：名字换算、`shard_id` 传递、递归加载与错误信息生成的完整实现。
  - **前提**：能读写 Python 的 `inspect`/生成器代码；读过本章权重映射部分。

下一章从“模型类怎么接进来”转到“attention 层调用哪个 kernel”：模型里的 `Attention` 层不会直接写 CUDA，而是通过 backend 枚举、能力校验与选择器找到具体实现。

→ [Ch 20 — Attention Backend 体系](./20-attention-backends.md)
