import torch


def describe(label: str, t: torch.Tensor, root: torch.Tensor) -> None:
    same_storage = t.untyped_storage().data_ptr() == root.untyped_storage().data_ptr()
    same_data_ptr = t.data_ptr() == root.data_ptr()
    base = None if t._base is None else tuple(t._base.shape)
    print(f"{label}: shape={tuple(t.shape)} stride={t.stride()} offset={t.storage_offset()}")
    delta = t.data_ptr() - root.data_ptr() if same_storage else None
    print(f"  same_storage={same_storage} same_data_ptr={same_data_ptr} data_ptr_delta={delta}")
    print(f"  is_contiguous={t.is_contiguous()} is_view={t._is_view()} base_is_root={t._base is root} base={base}")
    print(f"  requires_grad={t.requires_grad} grad_fn={type(t.grad_fn).__name__ if t.grad_fn is not None else None} version={t._version}")


def main() -> None:
    x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    print("--- storage sharing ---")
    describe("x", x, x)
    sliced = x[1:, 1:]
    describe("x[1:, 1:]", sliced, x)
    print("  sliced values:", sliced.tolist(), "nbytes:", sliced.nbytes, "storage nbytes:", sliced.untyped_storage().nbytes())

    transposed = x.t()
    describe("x.t()", transposed, x)
    transposed_contig = transposed.contiguous()
    describe("x.t().contiguous()", transposed_contig, x)

    cloned = x.clone()
    describe("x.clone()", cloned, x)
    print("  equal values:", torch.equal(cloned, x))

    detached = x.detach()
    describe("x.detach()", detached, x)

    print("\n--- autograd meta on views ---")
    xg = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    yg = xg[1:]
    describe("xg", xg, xg)
    describe("xg[1:]", yg, xg)
    print("  leaf in-place without no_grad:")
    try:
        xg.add_(10.0)
    except Exception as exc:
        print(f"    {type(exc).__name__}: {str(exc).strip()}")
    print("  before in-place (under no_grad): xg._version=", xg._version, "yg._version=", yg._version)
    with torch.no_grad():
        xg.add_(10.0)
    print("  after in-place: xg._version=", xg._version, "yg._version=", yg._version)
    print("  values: xg=", xg.tolist(), "yg=", yg.tolist())


if __name__ == "__main__":
    main()
