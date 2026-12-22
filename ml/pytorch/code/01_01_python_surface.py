import torch


def main() -> None:
    mro = " -> ".join(
        f"{cls.__module__}.{cls.__qualname__}" for cls in torch.Tensor.__mro__
    )
    print("Tensor MRO:", mro)
    print("torch.add:", type(torch.add).__name__, torch.add.__qualname__)
    print("Tensor.__add__:", torch.Tensor.__add__)

    x = torch.tensor([1.0, 2.0], requires_grad=True)
    y = x + 1.0
    print("x type:", type(x).__name__)
    print("isinstance TensorBase:", isinstance(x, torch._C.TensorBase))
    print("y values:", y.detach().tolist(), "grad_fn:", type(y.grad_fn).__name__)

    op = torch.ops.aten.add.Tensor
    print("op:", op, "class:", type(op).__name__)
    print("schema:", op._schema)
    print("dispatch keys:", torch._C._dispatch_keys(x))
    print("_C file:", torch._C.__file__.split("site-packages/")[-1])


if __name__ == "__main__":
    main()
