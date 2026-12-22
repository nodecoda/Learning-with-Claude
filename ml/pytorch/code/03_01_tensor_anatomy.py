import sys

import torch


def main() -> None:
    x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    storage = x.untyped_storage()
    print("x:", x.tolist())
    print("shape:", tuple(x.shape), "stride:", x.stride(), "offset:", x.storage_offset())
    print("numel:", x.numel(), "element_size:", x.element_size(), "nbytes:", x.nbytes)
    print("dtype:", x.dtype, "device:", x.device, "layout:", x.layout)
    print("is_contiguous:", x.is_contiguous(), "is_meta:", x.is_meta)
    print("requires_grad:", x.requires_grad, "is_leaf:", x.is_leaf)
    print("grad_fn:", x.grad_fn, "base:", x._base, "is_view:", x._is_view(), "version:", x._version)

    print("\nstorage:")
    print("  type:", type(storage), "nbytes:", storage.nbytes(), "size:", storage.size())
    print("  x.data_ptr() == storage.data_ptr():", x.data_ptr() == storage.data_ptr())
    print("  storage.data_ptr() != 0:", storage.data_ptr() != 0)
    print("  sys.getsizeof(x):", sys.getsizeof(x), "bytes; storage nbytes:", storage.nbytes())
    print("dispatch keys:", torch._C._dispatch_keys(x))
    print("isinstance TensorBase:", isinstance(x, torch._C.TensorBase))


if __name__ == "__main__":
    main()
