import torch


def row_major_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def check(label: str, shape: tuple[int, ...], strides: tuple[int, ...], storage_offset: int, flat_values: torch.Tensor) -> None:
    print(f"{label}: shape={shape} stride={strides} storage_offset={storage_offset}")
    for idx in [tuple(0 for _ in shape), tuple(s - 1 for s in shape)]:
        if len(shape) == 0:
            idx = ()
        storage_index = storage_offset
        for index, stride in zip(idx, strides):
            storage_index += index * stride
        print(f"  idx={idx}: storage_index={storage_index} value={flat_values[storage_index].item()}")
    print("  row_major(shape):", row_major_strides(shape), "mismatch:", row_major_strides(shape) != strides)


def main() -> None:
    flat = torch.arange(6.0)
    x = flat.reshape(2, 3)
    t = x.t()
    s = x[1:, 1:]
    print("flat:", flat.tolist())
    check("x [2,3] contiguous", tuple(x.shape), x.stride(), x.storage_offset(), flat)
    check("x.t() [3,2]", tuple(t.shape), t.stride(), t.storage_offset(), flat)
    check("x[1:,1:] [1,2]", tuple(s.shape), s.stride(), s.storage_offset(), flat)
    print("t values:", t.tolist(), "s values:", s.tolist())

    print("\nmanual check t[i,j] == flat[storage_offset + i*s0 + j*s1]:")
    for i in range(3):
        for j in range(2):
            idx = t.storage_offset() + i * t.stride()[0] + j * t.stride()[1]
            print(f"  t[{i},{j}]={t[i, j].item():.1f} flat[{idx}]={flat[idx].item():.1f} match={t[i,j].item() == flat[idx].item()}")


if __name__ == "__main__":
    main()
