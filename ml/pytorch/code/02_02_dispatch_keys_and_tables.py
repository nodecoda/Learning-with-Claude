import torch


SELECTED_PREFIXES = (
    "name:",
    "schema:",
    "CPU:",
    "Meta:",
    "BackendSelect:",
    "Autograd[alias]",
    "CompositeImplicitAutograd",
    "CompositeExplicitAutograd",
)


def show_keys(label: str, tensor: torch.Tensor) -> None:
    keys = torch._C._dispatch_keys(tensor)
    print(f"{label}: {keys}")
    print(f"  highest in tensor key set: {keys.highestPriorityTypeId()}")


def show_registrations(op_name: str) -> None:
    print(f"\n[{op_name}]")
    for line in torch._C._dispatch_dump(op_name).splitlines():
        if line.startswith(SELECTED_PREFIXES):
            print(" ", line.split(" :: ")[0])


def main() -> None:
    cpu_f32 = torch.ones(2, 3)
    show_keys("cpu float32", cpu_f32)
    show_keys("cpu int64", torch.ones(2, dtype=torch.int64))
    show_keys("meta", torch.empty(2, 3, device="meta"))

    tensor_keys = torch._C._dispatch_keys(cpu_f32)
    include = torch._C._dispatch_tls_local_include_set()
    exclude = torch._C._dispatch_tls_local_exclude_set()
    effective = (tensor_keys | include) - exclude
    print("\neffective keyset = (tensor_keys | include) - exclude")
    print("  include:", include)
    print("  exclude:", exclude)
    print("  effective:", effective)
    print("  highest:", effective.highestPriorityTypeId())

    for op_name in ("aten::add.Tensor", "aten::linear", "aten::conv2d", "aten::sum", "aten::zeros"):
        show_registrations(op_name)

    print("\nhas explicit registration for key:")
    for op_name in ("aten::add.Tensor", "aten::linear", "aten::conv2d", "aten::sum"):
        cpu = torch._C._dispatch_has_kernel_for_dispatch_key(op_name, "CPU")
        cia = torch._C._dispatch_has_kernel_for_dispatch_key(op_name, "CompositeImplicitAutograd")
        cea = torch._C._dispatch_has_kernel_for_dispatch_key(op_name, "CompositeExplicitAutograd")
        print(f"  {op_name}: CPU={cpu} CIA={cia} CEA={cea}")

    print("\ncomputed kernel for aten::linear at CPU:")
    print(" ", torch._C._dispatch_get_computed_kernel_for_dispatch_key("aten::linear", "CPU"))
    print("computed kernel for aten::sum at CPU:")
    print(" ", torch._C._dispatch_get_computed_kernel_for_dispatch_key("aten::sum", "CPU"))

    print("\nboxed/unboxed flags (from dump lines):")
    for op_name, key_prefix in (("aten::add.Tensor", "CPU:"), ("aten::zeros", "BackendSelect:")):
        line = next(line for line in torch._C._dispatch_dump(op_name).splitlines() if line.startswith(key_prefix))
        print(f"  {op_name}: {line[:line.find(' :: ')]} {line[line.rfind('['):]}")


if __name__ == "__main__":
    main()
