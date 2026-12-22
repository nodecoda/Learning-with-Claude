import torch


def show_error(label: str, fn) -> None:
    print(f"--- {label}")
    try:
        fn()
    except Exception as exc:
        print(type(exc).__name__, ":", str(exc).strip()[:500])


def main() -> None:
    def bad_schema() -> None:
        lib = torch.library.Library("ch02bad", "DEF")
        lib.define("f(Tensor x) -> Nope")

    def bad_dispatch_key() -> None:
        torch._C._dispatch_has_kernel_for_dispatch_key("aten::add.Tensor", "NotAKey")

    def missing_namespace() -> None:
        @torch.library.custom_op("scale_only", mutates_args=())
        def f(x: torch.Tensor) -> torch.Tensor:
            return x * 2

    show_error("schema return type is not a known type", bad_schema)
    show_error("dispatch key string cannot be parsed", bad_dispatch_key)
    show_error("custom_op name lacks namespace::", missing_namespace)


if __name__ == "__main__":
    main()
