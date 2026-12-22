import torch


def selected_dump(op_name: str) -> None:
    prefixes = (
        "name:",
        "schema:",
        "CPU:",
        "Meta:",
        "Autograd[alias]",
        "CompositeImplicitAutograd",
        "CompositeExplicitAutograd",
    )
    print(f"dump({op_name}):")
    for line in torch._C._dispatch_dump(op_name).splitlines():
        if line.startswith(prefixes):
            head = line.split(" :: ")[0]
            flags = line[line.rfind("["):] if "[" in line else ""
            print(" ", head, flags) if flags else print(" ", head)


def main() -> None:
    @torch.library.custom_op("ch02demo::scale_shift", mutates_args=())
    def scale_shift(x: torch.Tensor, scale: float, shift: float) -> torch.Tensor:
        return x * scale + shift

    op = torch.ops.ch02demo.scale_shift
    print("custom_op packet:", op, "overloads:", op.overloads())
    print("schema:", op.default._schema)
    selected_dump("ch02demo::scale_shift")
    out = op(torch.tensor([1.0, 2.0]), 2.0, 1.0)
    print("out:", out.tolist())
    print("has explicit CPU kernel:", torch._C._dispatch_has_kernel_for_dispatch_key("ch02demo::scale_shift", "CPU"))
    table = torch._C._dispatch_dump_table("ch02demo::scale_shift")
    cpu_line = next(line for line in table.splitlines() if line.startswith("CPU:"))
    print("computed CPU table entry:", cpu_line.split(" [", 1)[1].rstrip("]"))

    lib = torch.library.Library("ch02lib", "DEF")
    lib.define("axis_sum(Tensor x, int dim) -> Tensor")
    lib.impl("axis_sum", lambda x, dim: x.sum(dim=dim), "CPU")
    x = torch.arange(6.0).reshape(2, 3)
    print("\nLibrary CPU impl:")
    print("schema:", torch.ops.ch02lib.axis_sum.default._schema)
    selected_dump("ch02lib::axis_sum")
    got = torch.ops.ch02lib.axis_sum(x, 1)
    print("out:", got.tolist(), "ref:", x.sum(dim=1).tolist())
    print("has explicit CPU kernel:", torch._C._dispatch_has_kernel_for_dispatch_key("ch02lib::axis_sum", "CPU"))

    cia_lib = torch.library.Library("ch02cia", "DEF")
    cia_lib.define("double_plus_one(Tensor x) -> Tensor")
    cia_lib.impl("double_plus_one", lambda t: t * 2 + 1, "CompositeImplicitAutograd")
    print("\nCompositeImplicitAutograd registration:")
    selected_dump("ch02cia::double_plus_one")
    z = torch.tensor([1.0, 2.0], requires_grad=True)
    y = torch.ops.ch02cia.double_plus_one(z)
    print("out:", y.tolist(), "grad_fn:", type(y.grad_fn).__name__)
    y.sum().backward()
    print("input grad:", z.grad.tolist())


if __name__ == "__main__":
    main()
