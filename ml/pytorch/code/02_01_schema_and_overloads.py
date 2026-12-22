import torch


def main() -> None:
    packet = torch.ops.aten.add
    print("packet:", packet, "| class:", type(packet).__name__)
    print("qualified:", packet._qualified_op_name)
    print("overloads:", packet.overloads()[:5], "... total:", len(packet.overloads()))

    for name in ("Tensor", "Scalar", "out"):
        op = getattr(packet, name)
        print(f"{name}: class={type(op).__name__} name={op._name}")
        print(f"  schema={op._schema}")

    x = torch.tensor([1.0, 2.0])
    print("packet call x, 1.0 ->", packet(x, 1.0).tolist())
    print("Tensor overload ->", packet.Tensor(x, 1.0).tolist())
    print("Scalar overload ->", packet.Scalar(x, 1.0).tolist())

    print("torch.add:", type(torch.add).__name__, torch.add.__module__, torch.add.__qualname__)
    print("Tensor.__add__:", torch.Tensor.__add__)
    print("linear.default schema:", torch.ops.aten.linear.default._schema)


if __name__ == "__main__":
    main()
