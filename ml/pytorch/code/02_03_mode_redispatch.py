import torch
from torch.utils._python_dispatch import TorchDispatchMode


class LogOps(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        schema_name = str(func._schema).split("(")[0]
        print(f"  saw {func} | {schema_name}")
        return func(*args, **(kwargs or {}))


def run(label, fn) -> None:
    print(label)
    with LogOps():
        out = fn()
    grad_fn = type(out.grad_fn).__name__ if out.grad_fn is not None else None
    print(f"  out shape={tuple(out.shape)} grad_fn={grad_fn}")


def main() -> None:
    x = torch.arange(6.0).reshape(2, 3)
    w = torch.ones(4, 3)
    b = torch.zeros(4)
    conv_x = torch.ones(1, 1, 3, 3)
    conv_w = torch.ones(1, 1, 2, 2)

    run("x + 1.0", lambda: x + 1.0)
    run("aten.linear.default", lambda: torch.ops.aten.linear.default(x, w, b))
    run("aten.conv2d.default", lambda: torch.ops.aten.conv2d.default(conv_x, conv_w))

    print("aten.linear.default with AutogradCPU excluded from TLS:")
    with LogOps():
        torch._C._dispatch_tls_set_dispatch_key_excluded(torch._C.DispatchKey.AutogradCPU, True)
        try:
            out = torch.ops.aten.linear.default(x, w, b)
        finally:
            torch._C._dispatch_tls_set_dispatch_key_excluded(torch._C.DispatchKey.AutogradCPU, False)
    print(f"  out shape={tuple(out.shape)}")


if __name__ == "__main__":
    main()
