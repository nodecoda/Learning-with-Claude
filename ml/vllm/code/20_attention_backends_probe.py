"""Ch 20: Attention backend 枚举、能力表与 CPU 选择逻辑探针（不加载 GPU）。

运行：
  LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
  TRITON_DEFAULT_BACKEND=cpu \
  .scratch/vllm-env/bin/python ml/vllm/code/20_attention_backends_probe.py
"""

from __future__ import annotations

import torch

from vllm.platforms import CpuArchEnum, current_platform
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.cpu_attn import (
    CPUAttentionBackend,
    _get_attn_isa,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.selector import AttentionSelectorConfig

REPRESENTATIVE = (
    AttentionBackendEnum.CPU_ATTN,
    AttentionBackendEnum.CPU_MLA,
    AttentionBackendEnum.AMX_MLA,
    AttentionBackendEnum.FLASH_ATTN,
    AttentionBackendEnum.FLASHINFER,
    AttentionBackendEnum.TRITON_ATTN,
    AttentionBackendEnum.FLASHMLA,
)


def print_environment() -> None:
    print("== environment ==")
    print(f"platform={type(current_platform).__name__} device={current_platform.device_name}")
    print(f"cpu_arch={current_platform.get_cpu_architecture().name}")
    print(f"device_capability={current_platform.get_device_capability()}")
    print(
        "avx512="
        f"{torch.cpu._is_avx512_supported()} "
        f"amx={torch.cpu._is_amx_tile_supported()}"
    )


def print_enum_paths() -> None:
    print("\n== AttentionBackendEnum representative paths ==")
    for member in REPRESENTATIVE:
        print(f"{member.name} -> {member.get_path()}")

    print("\n== enum lookup failures ==")
    try:
        AttentionBackendEnum["NO_SUCH_BACKEND"]
    except ValueError as exc:
        first_sentence = str(exc).split(". Valid options are", 1)[0]
        print(f"unknown member -> ValueError: {first_sentence}. Valid options are ...")
    try:
        AttentionBackendEnum.CUSTOM.get_path()
    except ValueError as exc:
        print(f"CUSTOM without registration -> ValueError: {exc}")


def print_cpu_capabilities() -> None:
    print("\n== CPU_ATTN capability table ==")
    backend = CPUAttentionBackend
    print(f"name={backend.get_name()}")
    print(f"supported_dtypes={backend.supported_dtypes}")
    print(f"supported_kv_cache_dtypes={backend.supported_kv_cache_dtypes}")
    print(f"kernel_block_sizes={backend.get_supported_kernel_block_sizes()}")
    print(f"head_sizes={backend.get_supported_head_sizes()}")
    print(f"kv_cache_layouts={backend.supported_kv_cache_layouts()}")
    print(
        f"supports_non_causal={backend.supports_non_causal()} "
        f"supports_sliding_window={backend.supports_sliding_window()}"
    )
    for dtype in (None, "auto", "fp8"):
        print(
            f"supports_kv_cache_dtype({dtype!r})="
            f"{backend.supports_kv_cache_dtype(dtype)}"
        )
    for block_size in (32, 48, 64):
        print(
            f"supports_block_size({block_size})="
            f"{backend.supports_block_size(block_size)}"
        )

    print("\n== CPU_ATTN ISA decision (private helper) ==")
    for dtype, block_size, head_size, kv_dtype in (
        (torch.bfloat16, 64, 64, "auto"),
        (torch.float16, 48, 64, "auto"),
        (torch.bfloat16, 64, 64, "fp8"),
        (torch.bfloat16, 64, 80, "fp8"),
    ):
        try:
            isa = _get_attn_isa(dtype, block_size, head_size, kv_dtype)
            print(
                f"dtype={dtype} block={block_size} head={head_size} "
                f"kv={kv_dtype} -> {isa}"
            )
        except NotImplementedError as exc:
            print(
                f"dtype={dtype} block={block_size} head={head_size} "
                f"kv={kv_dtype} -> NotImplementedError: {exc}"
            )


def print_validation() -> None:
    print("\n== CPUAttentionBackend.validate_configuration ==")
    base = dict(
        head_size=64,
        dtype=torch.float16,
        kv_cache_dtype="auto",
        block_size=64,
        use_mla=False,
        has_sink=False,
        use_sparse=False,
        use_mm_prefix=False,
        use_per_head_quant_scales=False,
        device_capability=current_platform.get_device_capability(),
        attn_type="decoder",
    )
    cases = {
        "supported": {},
        "fp8_kv": {"kv_cache_dtype": "fp8"},
        "head48": {"head_size": 48},
        "block48": {"block_size": 48},
        "mla": {"use_mla": True},
        "sink": {"has_sink": True},
        "sparse": {"use_sparse": True},
    }
    for label, patch in cases.items():
        kwargs = {**base, **patch}
        reasons = CPUAttentionBackend.validate_configuration(**kwargs)
        print(f"{label}: {reasons}")


def print_selection() -> None:
    print("\n== CpuPlatform.get_attn_backend_cls selection ==")
    # selected_backend 不是 AttentionSelectorConfig 字段，单独传。
    def run(label: str, selected: AttentionBackendEnum | None, **overrides) -> None:
        cfg_kwargs = dict(
            head_size=64,
            dtype=torch.float16,
            kv_cache_dtype="auto",
            block_size=64,
        )
        cfg_kwargs.update(overrides)
        cfg = AttentionSelectorConfig(**cfg_kwargs)
        try:
            path = current_platform.get_attn_backend_cls(selected, cfg)
            print(f"{label} -> {path}")
        except Exception as exc:  # noqa: BLE001
            print(f"{label} -> {type(exc).__name__}: {exc}")

    run("auto", None)
    run("explicit FLASH_ATTN", AttentionBackendEnum.FLASH_ATTN)
    run("mla auto", None, use_mla=True, head_size=576)
    run("explicit CPU_MLA + mla", AttentionBackendEnum.CPU_MLA, use_mla=True, head_size=576)
    run("sparse", None, use_sparse=True)
    run("fp8 kv", None, kv_cache_dtype="fp8")
    run("block_size=48 (selection only)", None, block_size=48)


def main() -> None:
    print_environment()
    print_enum_paths()
    print_cpu_capabilities()
    print_validation()
    print_selection()


if __name__ == "__main__":
    main()
