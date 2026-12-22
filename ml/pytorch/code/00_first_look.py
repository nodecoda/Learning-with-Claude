"""Ch 00 — 从一次 torch.add 看三层栈的入口。"""
import torch

x = torch.tensor(1.0, requires_grad=True)
y = x + 1.0
print("y =", y)
print("y.grad_fn =", type(y.grad_fn).__name__)
print("x.is_leaf =", x.is_leaf, " y.is_leaf =", y.is_leaf)

op = torch.ops.aten.add.Tensor
print("op =", op)
print("schema =", op._schema)

dump = torch._C._dispatch_dump("aten::add.Tensor")
for line in dump.splitlines()[:8]:
    print(line)
