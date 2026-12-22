import torch


def show_error(label: str, fn) -> None:
    print(f"{label}:")
    try:
        result = fn()
        print("  ->", result)
    except Exception as exc:
        print(f"  {type(exc).__name__}: {str(exc).strip()[:400]}")


def main() -> None:
    m = torch.empty(2, 3, device="meta")
    ms = m.untyped_storage()
    print("--- meta tensor ---")
    print("shape:", tuple(m.shape), "stride:", m.stride(), "offset:", m.storage_offset())
    print("numel:", m.numel(), "element_size:", m.element_size(), "nbytes:", m.nbytes)
    print("device:", m.device, "layout:", m.layout, "is_meta:", m.is_meta, "contiguous:", m.is_contiguous())
    print("m.data_ptr():", m.data_ptr(), "storage:", type(ms).__name__, "storage.data_ptr():", ms.data_ptr(), "storage.nbytes():", ms.nbytes())
    print("dispatch keys:", torch._C._dispatch_keys(m))
    print("m[0, 0] ->", repr(m[0, 0]))
    show_error("m.sum().item()", lambda: m.sum().item())
    show_error("m.tolist()", lambda: m.tolist())
    show_error("m.numpy()", lambda: m.numpy())

    print("\n--- sparse COO layout ---")
    sparse = torch.sparse_coo_tensor(
        indices=torch.tensor([[0, 1], [1, 0]]),
        values=torch.tensor([1.0, 2.0]),
        size=(2, 2),
    )
    print("layout:", sparse.layout, "is_sparse:", sparse.is_sparse, "shape:", tuple(sparse.shape))
    print("stride:", sparse.stride(), "storage_offset:", sparse.storage_offset())
    show_error("sparse.untyped_storage()", lambda: sparse.untyped_storage())
    print("to_dense:", sparse.to_dense().tolist())


if __name__ == "__main__":
    main()
