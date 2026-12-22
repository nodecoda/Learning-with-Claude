import torch
from torch.utils._python_dispatch import TorchDispatchMode


class LogMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        print(f"mode: {func} | {func._schema}")
        return func(*args, **kwargs)


def main() -> None:
    dump = torch._C._dispatch_dump("aten::add.Tensor")
    prefixes = (
        "name:",
        "schema:",
        "MkldnnCPU:",
        "CPU:",
        "Meta:",
        "Autograd[alias]:",
    )
    print("dispatch dump (selected):")
    for line in dump.splitlines():
        if line.startswith(prefixes):
            print(" ", line)

    x = torch.tensor([1.0, 2.0], requires_grad=True)
    print("x + 1.0:")
    with LogMode():
        y = x + 1.0
    print("  result:", y.detach().tolist(), "grad_fn:", type(y.grad_fn).__name__)

    print("torch.add(x, 1.0):")
    with LogMode():
        z = torch.add(x, 1.0)
    print("  result:", z.detach().tolist(), "grad_fn:", type(z.grad_fn).__name__)


if __name__ == "__main__":
    main()
