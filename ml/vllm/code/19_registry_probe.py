"""Ch 19: 模型注册表、适配接口与权重名映射探针（不加载任何真实权重）。

运行：
  LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
  TRITON_DEFAULT_BACKEND=cpu \
  .scratch/vllm-env/bin/python ml/vllm/code/19_registry_probe.py
"""

from __future__ import annotations

import importlib

import torch
from torch import nn

from vllm.model_executor.models.interfaces import supports_lora, supports_pp
from vllm.model_executor.models.interfaces_base import (
    is_text_generation_model,
    is_vllm_model,
)
from vllm.model_executor.models.registry import ModelRegistry
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper


def describe_interface(cls: type[nn.Module]) -> str:
    return (
        f"is_vllm_model={is_vllm_model(cls)} "
        f"is_text_generation_model={is_text_generation_model(cls)} "
        f"supports_lora={supports_lora(cls)} "
        f"supports_pp={supports_pp(cls)} "
        f"embed_input_ids={hasattr(cls, 'embed_input_ids')} "
        f"get_input_embeddings={hasattr(cls, 'get_input_embeddings')}"
    )


def probe_registry() -> None:
    print("== registry entries ==")
    for arch in ("OPTForCausalLM", "LlamaForCausalLM", "Qwen3ForCausalLM"):
        entry = ModelRegistry.models[arch]
        cls = entry.load_model_cls()
        info = entry.inspect_model_cls()
        print(f"{arch}: entry={type(entry).__name__}")
        print(f"  module={entry.module_name} class={entry.class_name}")
        print(f"  loaded={cls.__module__}.{cls.__qualname__}")
        print(f"  {describe_interface(cls)}")
        print(
            f"  info={type(info).__name__} arch={info.architecture} "
            f"text_gen={info.is_text_generation_model} "
            f"lora={info.supports_lora} pp={info.supports_pp}"
        )

    print("\n== Llama registry target vs native llama.py ==")
    reg_cls = ModelRegistry.models["LlamaForCausalLM"].load_model_cls()
    llama_mod = importlib.import_module("vllm.model_executor.models.llama")
    native_cls = llama_mod.LlamaForCausalLM
    print(f"registry target: {reg_cls.__module__}.{reg_cls.__qualname__}")
    print(f"native class:    {native_cls.__module__}.{native_cls.__qualname__}")
    print(f"same object: {reg_cls is native_cls}")
    print(f"native {describe_interface(native_cls)}")


def probe_mappers() -> None:
    print("\n== stacked weight mapping ==")
    probe_names = (
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
    )
    llama_native = importlib.import_module(
        "vllm.model_executor.models.llama"
    ).LlamaForCausalLM
    qwen3_cls = ModelRegistry.models["Qwen3ForCausalLM"].load_model_cls()
    for label, cls in (("Llama (native class)", llama_native), ("Qwen3", qwen3_cls)):
        print(f"[{label}]")
        for name in probe_names:
            for mapped_name, tensor in cls.hf_to_vllm_mapper.apply(
                [(name, torch.zeros(1))]
            ):
                shard_id = getattr(tensor, "shard_id", None)
                print(f"  {name} -> {mapped_name} shard_id={shard_id}")

    opt_mapper = ModelRegistry.models["OPTForCausalLM"].load_model_cls().hf_to_vllm_mapper
    print("[OPT prefix + stacked]")
    for name in (
        "decoder.embed_tokens.weight",
        "decoder.layers.0.self_attn.q_proj.weight",
    ):
        for mapped_name, tensor in opt_mapper.apply([(name, torch.zeros(1))]):
            print(
                f"  {name} -> {mapped_name} "
                f"shard_id={getattr(tensor, 'shard_id', None)}"
            )


class ToyCausalLM(nn.Module):
    """展示 vLLM 模型接口约束的最小骨架（不接真实 tokenizer/config）。"""

    def __init__(self, *, vllm_config=None, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.prefix = prefix
        self.embed = nn.Embedding(16, 8)
        self.proj = nn.Linear(8, 16, bias=False)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed(input_ids)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        hidden = self.embed_input_ids(input_ids)
        return hidden + positions.to(hidden.dtype).unsqueeze(-1) * 0.0

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden_states)


def probe_toy_model() -> None:
    print("\n== toy model registration and weights ==")
    ModelRegistry.register_model("ToyCausalLM", ToyCausalLM)
    cls = ModelRegistry.models["ToyCausalLM"].load_model_cls()
    print(f"registered={cls.__module__}.{cls.__qualname__}")
    print(f"interface: {describe_interface(cls)}")

    model = ToyCausalLM()
    checkpoint = [
        ("gpt.embed.weight", torch.ones(16, 8)),
        ("gpt.proj.weight", torch.full((16, 8), 2.0)),
    ]
    mapper = WeightsMapper(orig_to_new_prefix={"gpt.": ""})
    loaded = AutoWeightsLoader(model).load_weights(checkpoint, mapper=mapper)
    print(f"loaded={sorted(loaded)}")
    print(
        f"embed_sum={float(model.embed.weight.detach().sum())} "
        f"proj_sum={float(model.proj.weight.detach().sum())}"
    )

    ids = torch.tensor([1, 2, 3])
    positions = torch.tensor([0, 1, 2])
    hidden = model(ids, positions)
    logits = model.compute_logits(hidden)
    print(f"hidden.shape={tuple(hidden.shape)} logits.shape={tuple(logits.shape)}")

    print("\n== failure examples ==")
    try:
        ModelRegistry.register_model("BadArch", "not_a_qualified_name")
    except ValueError as exc:
        print(f"bad registration -> ValueError: {exc}")

    try:
        wrong_prefix = WeightsMapper(orig_to_new_prefix={"gpt.": "model."})
        AutoWeightsLoader(ToyCausalLM()).load_weights(
            checkpoint, mapper=wrong_prefix
        )
    except ValueError as exc:
        # The real message appends a set of available params whose repr order
        # depends on hash randomization; print only the deterministic sentence.
        message = str(exc).split(" The available parameters", 1)[0]
        print(f"wrong prefix -> ValueError: {message}")

    try:
        ModelRegistry.models["NoSuchArch"]
    except KeyError as exc:
        print(f"unknown architecture -> KeyError: {exc}")


def main() -> None:
    probe_registry()
    probe_mappers()
    probe_toy_model()


if __name__ == "__main__":
    main()
