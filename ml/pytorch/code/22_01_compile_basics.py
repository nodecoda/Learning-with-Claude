"""Ch 22 实测 1：torch.compile 入口、默认 Inductor backend、fullgraph 与训练梯度一致性。

运行（仓库根目录）：
    .scratch/pytorch-env/bin/python ml/pytorch/code/22_01_compile_basics.py
"""

import torch


def main():
    torch.manual_seed(0)
    print("torch:", torch.__version__, "threads:", torch.get_num_threads())
    print("default backend:", torch.compiler.get_default_backend())
    print("in-tree backends:", torch._dynamo.list_backends())

    # 1) 最小函数：默认 backend 是 inductor，输出必须与 eager 一致
    def f(x):
        return torch.relu(x * 2.0 + 1.0)

    x = torch.randn(4, 8)
    compiled_f = torch.compile(f)
    y_eager = f(x)
    y_compiled = compiled_f(x)
    print("eager is_compiling:", torch.compiler.is_compiling())
    print("compiled shape/dtype:", tuple(y_compiled.shape), y_compiled.dtype)
    print("matches eager:", torch.allclose(y_compiled, y_eager))

    # 2) fullgraph=True：整个函数必须落进一张图
    compiled_full = torch.compile(f, fullgraph=True)
    y_full = compiled_full(x)
    print("fullgraph matches eager:", torch.allclose(y_full, y_eager))

    # 3) 训练一步：compile 一个 nn.Module，比较前向 loss 与所有参数梯度
    def make_model():
        return torch.nn.Sequential(
            torch.nn.Linear(16, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 8),
        )

    torch.manual_seed(1)
    model_eager = make_model()
    model_compiled = make_model()
    model_compiled.load_state_dict(model_eager.state_dict())

    xb = torch.randn(32, 16)

    def loss_fn(model, batch):
        return model(batch).pow(2).mean()

    loss_eager = loss_fn(model_eager, xb)
    loss_eager.backward()

    compiled_model = torch.compile(model_compiled)
    loss_compiled = loss_fn(compiled_model, xb)
    loss_compiled.backward()

    print("loss close:", torch.allclose(loss_eager, loss_compiled))
    grad_close = all(
        torch.allclose(pe.grad, pc.grad)
        for pe, pc in zip(model_eager.parameters(), model_compiled.parameters())
    )
    print("all param grads close:", grad_close)
    print("num params:", sum(p.numel() for p in model_eager.parameters()))


if __name__ == "__main__":
    main()
