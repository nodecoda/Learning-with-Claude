"""Ch 23 实测 1：torch.library.custom_op + register_fake + register_autograd + opcheck。

运行（仓库根目录）：
    .scratch/pytorch-env/bin/python ml/pytorch/code/23_01_custom_op_basics.py
"""

import torch
from torch import Tensor


@torch.library.custom_op("pytorch_course_ch23::scale_relu", mutates_args=())
def scale_relu(x: Tensor, scale: float) -> Tensor:
    """eager 实现：返回 relu(x * scale)，不修改输入。"""
    return torch.relu(x * scale)


@scale_relu.register_fake
def _scale_relu_fake(x, scale):
    # fake impl 只描述输出元数据；这里输出 shape/stride/dtype/device 与输入一致
    return torch.empty_like(x)


def _setup_context(ctx, inputs, output):
    x, scale = inputs
    ctx.save_for_backward(x)
    ctx.scale = scale


def _backward(ctx, grad):
    (x,) = ctx.saved_tensors
    # 梯度 stride 不保证与 forward 输出一致；用 PyTorch 组合算子可自动处理
    return grad * ((x * ctx.scale) > 0) * ctx.scale, None


scale_relu.register_autograd(_backward, setup_context=_setup_context)


def main():
    torch.manual_seed(0)
    print("schema:", torch.ops.pytorch_course_ch23.scale_relu.default._schema)

    dump = torch._C._dispatch_dump("pytorch_course_ch23::scale_relu")
    print("dispatch_dump (节选):")
    for line in dump.splitlines()[:6]:
        print(" ", line.replace(str(torch.__file__).rsplit("/torch/", 1)[0], "<site-packages>"))

    x = torch.randn(4, 5, requires_grad=True)
    y = scale_relu(x, 2.0)
    ref = torch.relu(x * 2.0)
    print("eager forward close:", torch.allclose(y, ref))
    print("eager grad_fn:", type(y.grad_fn).__name__)

    grad_custom = torch.autograd.grad(y.sum(), x)[0]
    grad_ref = torch.autograd.grad(ref.sum(), x)[0]
    print("eager grad close:", torch.allclose(grad_custom, grad_ref))

    # opcheck：schema / autograd 注册 / fake / AOT dispatch 动态测试
    result = torch.library.opcheck(scale_relu, (x, 2.0))
    print("opcheck:", result)

    # 非连续输入也要通过 fake 的 stride 检查
    xt = torch.randn(3, 4).t()
    print("non-contiguous input strides:", xt.stride(), "is_contiguous:", xt.is_contiguous())
    print("opcheck non-contiguous:", torch.library.opcheck(scale_relu, (xt, 2.0)))

    # gradcheck 要求 float64，并避开 ReLU 在 0 处的不可导点
    x64 = torch.tensor(
        [[-2.0, -0.5, 0.5, 1.0], [0.25, -1.5, 2.0, -0.75]],
        dtype=torch.float64,
        requires_grad=True,
    )
    print("gradcheck (float64):", torch.autograd.gradcheck(lambda t: scale_relu(t, 2.0), (x64,)))

    # torch.compile：fullgraph 下 custom op 作为不透明节点进入图
    xc = torch.randn(4, 5, requires_grad=True)
    compiled_fn = torch.compile(lambda t: scale_relu(t, 2.0) + 1.0, fullgraph=True)
    yc = compiled_fn(xc)
    ref_compiled = torch.relu(xc.detach() * 2.0) + 1.0
    print("compiled forward close:", torch.allclose(yc, ref_compiled))
    yc.sum().backward()
    xr = xc.detach().clone().requires_grad_(True)
    (torch.relu(xr * 2.0) + 1.0).sum().backward()
    print("compiled backward close:", torch.allclose(xc.grad, xr.grad))

    # 自定义 backend 观察 Dynamo 交给后端的图节点：custom op 是一个不透明 call_function
    nodes = []

    def inspect_backend(gm, example_inputs):
        nodes.extend((n.op, n.name, str(n.target)) for n in gm.graph.nodes)
        return gm.forward

    torch._dynamo.reset()
    inspect_fn = torch.compile(
        lambda t: scale_relu(t, 2.0) + 1.0, backend=inspect_backend, fullgraph=True
    )
    inspect_fn(xc.detach())
    print("dynamo graph nodes:", nodes)


if __name__ == "__main__":
    main()
