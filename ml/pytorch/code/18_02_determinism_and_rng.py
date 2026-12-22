from __future__ import annotations

import warnings

import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info


class WorkerProbe(Dataset):
    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int) -> torch.Tensor:
        info = get_worker_info()
        worker_id = -1 if info is None else info.id
        seed_mod = -1 if info is None else info.seed % 1_000_000
        initial_seed_mod = (
            -1 if info is None else torch.initial_seed() % 1_000_000
        )
        return torch.tensor(
            [index, worker_id, seed_mod, initial_seed_mod], dtype=torch.int64
        )


def rng_state_demo() -> None:
    torch.manual_seed(1234)
    state = torch.get_rng_state()
    before = torch.rand(3)
    torch.set_rng_state(state)
    after = torch.rand(3)
    print("rng_state:", state.dtype, tuple(state.shape), state.device)
    print("before_restore:", [round(v, 6) for v in before.tolist()])
    print("after_restore: ", [round(v, 6) for v in after.tolist()])
    print("restored_equal:", torch.equal(before, after))


def dataloader_worker_demo() -> None:
    torch.manual_seed(123)
    main_loader = DataLoader(WorkerProbe(), batch_size=3, num_workers=0)
    main_row = next(iter(main_loader))[0].tolist()
    print("workers=0_first_row:", main_row)

    records = []
    for _ in range(2):
        torch.manual_seed(123)
        loader = DataLoader(WorkerProbe(), batch_size=3, shuffle=False, num_workers=2)
        run = []
        for batch in loader:
            rows = batch.tolist()
            run.append({"rows": rows, "worker_ids": [row[1] for row in rows]})
        records.append(run)
    print("workers=2_run1_worker_ids:", [item["worker_ids"] for item in records[0]])
    print("workers=2_run1_first_batch_rows:", records[0][0]["rows"])
    print("workers=2_run2_equal:", records[0] == records[1])


def deterministic_error_demo() -> None:
    torch.use_deterministic_algorithms(True)
    try:
        torch.zeros(4).put_(
            torch.tensor([0, 1]), torch.tensor([1.0, 2.0]), accumulate=False
        )
    except RuntimeError as exc:
        message = str(exc).split(" You can turn off")[0]
        print("deterministic_error:", type(exc).__name__, message)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.use_deterministic_algorithms(True, warn_only=True)
        result = torch.zeros(4).put_(
            torch.tensor([0, 1]), torch.tensor([1.0, 2.0]), accumulate=False
        )
    print("warn_only_result:", result.tolist())
    print("warn_only_warning_count:", len(caught))
    torch.use_deterministic_algorithms(False)


def threads_reduction_demo() -> None:
    torch.manual_seed(0)
    x = torch.randn(200_000)
    for threads in (1, 2, 4):
        torch.set_num_threads(threads)
        value = (x.sin() * x.cos()).sum()
        print(
            f"threads={threads}: sum={value.item():.12f} hex={value.item().hex()}"
        )
    torch.set_num_threads(1)


def mkldnn_flag_demo() -> None:
    default_flag = torch.backends.mkldnn.deterministic
    torch.manual_seed(11)
    a = torch.randn(64, 128)
    w = torch.randn(128, 10)
    outputs = []
    for flag in (False, True):
        torch.backends.mkldnn.deterministic = flag
        first = a @ w
        second = a @ w
        outputs.append(first)
        print(
            f"mkldnn.deterministic={flag}: repeat_equal={torch.equal(first, second)}"
        )
    print(
        "mkldnn_default:",
        default_flag,
        "flag_false_vs_true_equal:",
        torch.equal(outputs[0], outputs[1]),
    )
    torch.backends.mkldnn.deterministic = default_flag


def main() -> None:
    rng_state_demo()
    dataloader_worker_demo()
    deterministic_error_demo()
    threads_reduction_demo()
    mkldnn_flag_demo()


if __name__ == "__main__":
    main()
