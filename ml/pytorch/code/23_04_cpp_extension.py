"""Ch 23 实测 4：最小 CPU C++ 扩展（load_inline）并接入 torch.library.custom_op。

首次编译需要 g++、Python 头文件与 PyTorch 头文件，通常几十秒；本脚本使用
临时 build_directory 以测冷构建时间。输出中的耗时只作本机示例。
"""

import tempfile
import time

import torch
from torch import Tensor
from torch.utils.cpp_extension import load_inline

CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor scale_relu_cpu(torch::Tensor x, double scale) {
  TORCH_CHECK(x.is_cpu(), "scale_relu_cpu expects a CPU tensor");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32, "scale_relu_cpu expects float32");
  auto xc = x.contiguous();
  auto out = torch::empty_like(xc);
  const int64_t n = xc.numel();
  const float* xp = xc.data_ptr<float>();
  float* op = out.data_ptr<float>();
  const float s = static_cast<float>(scale);
  for (int64_t i = 0; i < n; ++i) {
    float v = xp[i] * s;
    op[i] = v > 0.0f ? v : 0.0f;
  }
  return out;
}
"""


def main():
    build_dir = tempfile.mkdtemp(prefix="pytorch_course_ch23_cpp_")
    print("build_dir:", build_dir)
    print("torch:", torch.__version__, "threads:", torch.get_num_threads())

    t0 = time.perf_counter()
    ext = load_inline(
        name="pytorch_course_ch23_scale_relu_ext",
        cpp_sources=CPP_SOURCE,
        functions=["scale_relu_cpu"],
        build_directory=build_dir,
        extra_cflags=["-O2"],
        verbose=False,
    )
    build_seconds = time.perf_counter() - t0
    print(f"build sec (cold, temp dir): {build_seconds:.2f}")

    x = torch.tensor([-2.0, 0.0, 1.0, 4.0])
    y = ext.scale_relu_cpu(x, 2.0)
    print("cpp eager:", y)
    print("matches torch reference:", torch.allclose(y, torch.relu(x * 2.0)))

    # 包成 custom op，补 fake 与 autograd，才能进入 compile/export
    @torch.library.custom_op("pytorch_course_ch23::cpp_scale_relu", mutates_args=())
    def cpp_scale_relu(t: Tensor, scale: float) -> Tensor:
        return ext.scale_relu_cpu(t, scale)

    @cpp_scale_relu.register_fake
    def _(t, scale):
        # C++ 实现先 contiguous 再 empty_like，fake 也要匹配这个 stride
        return torch.empty_like(t.contiguous())

    def setup_context(ctx, inputs, output):
        t, scale = inputs
        ctx.save_for_backward(t)
        ctx.scale = scale

    def backward(ctx, grad):
        (t,) = ctx.saved_tensors
        return grad * ((t * ctx.scale) > 0) * ctx.scale, None

    cpp_scale_relu.register_autograd(backward, setup_context=setup_context)

    print("opcheck (contiguous):", torch.library.opcheck(cpp_scale_relu, (x, 2.0)))
    xt = torch.randn(3, 4).t()
    print("opcheck (non-contiguous strides):",
          torch.library.opcheck(cpp_scale_relu, (xt, 2.0)))

    xr = torch.tensor([-2.0, 0.0, 1.0, 4.0], requires_grad=True)
    compiled = torch.compile(lambda t: cpp_scale_relu(t, 2.0), fullgraph=True)
    out = compiled(xr)
    out.sum().backward()
    print("compiled out:", out)
    print("compiled grad:", xr.grad)


if __name__ == "__main__":
    main()
