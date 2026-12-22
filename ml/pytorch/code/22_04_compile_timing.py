"""Ch 22 实测 4：先 warmup 再计时的 CPU Inductor 示例计时。

注意：计时受并发负载、CPU 频率和线程数影响。本脚本只给出可复现的条件与
一次真实输出，不作为跨机器性能结论。
"""

import statistics
import time

import torch

BATCH, IN_FEATURES, HIDDEN, OUT_FEATURES = 512, 256, 1024, 128
WARMUP, ROUNDS = 5, 20


def make_model():
    return torch.nn.Sequential(
        torch.nn.Linear(IN_FEATURES, HIDDEN),
        torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN, OUT_FEATURES),
    )


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    x = torch.randn(BATCH, IN_FEATURES)

    model_eager = make_model()
    model_compiled = make_model()
    model_compiled.load_state_dict(model_eager.state_dict())

    def train_step(model):
        loss = model(x).pow(2).mean()
        loss.backward()
        model.zero_grad(set_to_none=True)

    for _ in range(WARMUP):
        train_step(model_eager)
    eager_samples = []
    for _ in range(ROUNDS):
        t0 = time.perf_counter()
        train_step(model_eager)
        eager_samples.append(time.perf_counter() - t0)

    torch._dynamo.reset()
    compiled_model = torch.compile(model_compiled)

    # 第一次调用：Dynamo 捕获 + Inductor 编译 + 首次执行
    t0 = time.perf_counter()
    train_step(compiled_model)
    first_call_sec = time.perf_counter() - t0

    # 第二次调用：确认已过编译区，只测 steady-state
    t0 = time.perf_counter()
    train_step(compiled_model)
    second_call_ms = (time.perf_counter() - t0) * 1000

    for _ in range(WARMUP):
        train_step(compiled_model)
    compiled_samples = []
    for _ in range(ROUNDS):
        t0 = time.perf_counter()
        train_step(compiled_model)
        compiled_samples.append(time.perf_counter() - t0)

    eager_median_ms = statistics.median(eager_samples) * 1000
    compiled_median_ms = statistics.median(compiled_samples) * 1000

    print("conditions:")
    print(f"  batch={BATCH} in={IN_FEATURES} hidden={HIDDEN} out={OUT_FEATURES}")
    print(f"  dtype=float32 threads={torch.get_num_threads()} warmup={WARMUP} rounds={ROUNDS}")
    print(f"  torch={torch.__version__} cpu-only=True")
    print("results:")
    print(f"  compile+first_train_step: {first_call_sec:.3f} s")
    print(f"  second_train_step: {second_call_ms:.3f} ms")
    print(f"  eager median: {eager_median_ms:.3f} ms (min {min(eager_samples) * 1000:.3f} ms)")
    print(f"  compiled median: {compiled_median_ms:.3f} ms (min {min(compiled_samples) * 1000:.3f} ms)")
    print(f"  median ratio (eager/compiled): {eager_median_ms / compiled_median_ms:.2f}x")


if __name__ == "__main__":
    main()
