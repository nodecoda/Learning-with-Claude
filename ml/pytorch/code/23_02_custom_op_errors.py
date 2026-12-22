"""Ch 23 实测 2：custom op 的常见错误——缺 fake、fake 形状/stride 错、缺 autograd、mutates_args 错。"""

import torch
from torch import Tensor


def show_exception(tag, fn):
    try:
        fn()
        print(f"[{tag}] no exception")
    except Exception as exc:  # noqa: BLE001
        lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
        print(f"[{tag}] {type(exc).__name__}: {lines[0]}")
        if len(lines) > 1:
            print(f"    {lines[1][:500]}")


def show_opcheck_failures(tag, op, args):
    result = torch.library.opcheck(op, args, raise_exception=False)
    bad = {
        name: str(value).splitlines()[0][:230]
        for name, value in result.items()
        if value != "SUCCESS"
    }
    print(f"[{tag}] opcheck failures: {bad if bad else 'none'}")


def main():
    x = torch.randn(4, 5)

    # 1) 没有 register_fake：eager 能跑，compile 失败
    @torch.library.custom_op("pytorch_course_ch23_err::nofake", mutates_args=())
    def nofake(t: Tensor) -> Tensor:
        return torch.relu(t * 2.0)

    print("nofake eager close:", torch.allclose(nofake(x), torch.relu(x * 2.0)))
    show_exception(
        "nofake+compile",
        lambda: torch.compile(lambda t: nofake(t), fullgraph=True)(x),
    )

    # 2) fake 返回错 shape
    @torch.library.custom_op("pytorch_course_ch23_err::bad_shape", mutates_args=())
    def bad_shape(t: Tensor) -> Tensor:
        return t * 2.0

    @bad_shape.register_fake
    def _(t):
        return torch.empty(t.shape[:-1], dtype=t.dtype, device=t.device)

    show_opcheck_failures("bad_shape", bad_shape, (x,))
    show_exception(
        "bad_shape+compile",
        lambda: torch.compile(lambda t: bad_shape(t), fullgraph=True)(x),
    )

    # 3) fake 的 stride 与实际实现不一致（实现先 contiguous，fake 却沿用输入 stride）
    @torch.library.custom_op("pytorch_course_ch23_err::bad_stride", mutates_args=())
    def bad_stride(t: Tensor, scale: float) -> Tensor:
        return torch.relu(t.contiguous() * scale)

    @bad_stride.register_fake
    def _(t, scale):
        return torch.empty_like(t)

    xt = torch.randn(3, 4).t()
    print("bad_stride input strides:", xt.stride(),
          "eager output strides:", bad_stride(xt, 2.0).stride())
    show_opcheck_failures("bad_stride", bad_stride, (xt, 2.0))

    # 4) 没有 register_autograd：前向可用，反向报错
    @torch.library.custom_op("pytorch_course_ch23_err::noautograd", mutates_args=())
    def noautograd(t: Tensor) -> Tensor:
        return t * 3.0

    @noautograd.register_fake
    def _(t):
        return torch.empty_like(t)

    xr = torch.randn(3, 4, requires_grad=True)
    yr = noautograd(xr)
    print("noautograd forward requires_grad:", yr.requires_grad)
    show_exception("noautograd+backward", lambda: yr.sum().backward())
    show_opcheck_failures("noautograd", noautograd, (xr,))

    # 5) mutates_args 声明为空，但实现原地改了输入（返回 clone 以免触发别名检查）
    @torch.library.custom_op("pytorch_course_ch23_err::bad_mutate", mutates_args=())
    def bad_mutate(t: Tensor) -> Tensor:
        t.mul_(2.0)
        return t.clone()

    @bad_mutate.register_fake
    def _(t):
        return torch.empty_like(t)

    show_opcheck_failures("bad_mutate", bad_mutate, (torch.randn(4),))

    # 6) 输出直接别名输入（即使声明 mutates_args=() 的普通函数也会被检查）
    @torch.library.custom_op("pytorch_course_ch23_err::alias_output", mutates_args=())
    def alias_output(t: Tensor) -> Tensor:
        return t

    @alias_output.register_fake
    def _(t):
        return torch.empty_like(t)

    show_exception("alias_output", lambda: alias_output(torch.randn(4)))

    # 7) torch.library.Library.define 重复注册同名 schema
    lib = torch.library.Library("pytorch_course_ch23_dup", "DEF")
    lib.define("foo(Tensor x) -> Tensor")
    show_exception("duplicate define", lambda: lib.define("foo(Tensor x) -> Tensor"))

    # 8) custom_op 同名重定义：2.16 不报错，后注册的实现覆盖前者
    @torch.library.custom_op("pytorch_course_ch23_err::dup", mutates_args=())
    def dup_first(t: Tensor) -> Tensor:
        return t

    @torch.library.custom_op("pytorch_course_ch23_err::dup", mutates_args=())
    def dup_second(t: Tensor) -> Tensor:
        return t * 2.0

    probe = torch.tensor([1.0])
    print("[dup custom_op] first wrapper:", dup_first(probe), "second:", dup_second(probe))


if __name__ == "__main__":
    main()
