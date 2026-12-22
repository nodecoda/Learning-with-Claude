"""Ch 23 实测 3：旧式 torch.library.define / impl 与 Library(...) 显式 schema 注册。"""

import torch


def main():
    # 1) 模块级 define/impl：显式写 schema，再按 device key 注册实现
    torch.library.define("pytorch_course_ch23_legacy::add_one", "(Tensor x) -> Tensor")
    torch.library.impl(
        "pytorch_course_ch23_legacy::add_one",
        "CPU",
        lambda x: x + 1.0,
    )

    x = torch.tensor([1.0, 2.0])
    print("schema:", torch.ops.pytorch_course_ch23_legacy.add_one.default._schema)
    print("module API eager:", torch.ops.pytorch_course_ch23_legacy.add_one(x))

    # 旧式 API 不会自动生成 fake；显式补一个才能配合 compile/export
    @torch.library.register_fake("pytorch_course_ch23_legacy::add_one")
    def _(t):
        return torch.empty_like(t)

    compiled = torch.compile(
        lambda t: torch.ops.pytorch_course_ch23_legacy.add_one(t) * 2.0
    )
    print("compiled:", compiled(x))

    dump = torch._C._dispatch_dump("pytorch_course_ch23_legacy::add_one")
    print("dispatch keys registered:")
    for line in dump.splitlines():
        if line.startswith(("CPU", "Meta", "Composite")):
            print(" ", line.split("::")[0].strip())

    # 2) Library 对象风格：一次持有 DEF 句柄，再 define/impl
    lib = torch.library.Library("pytorch_course_ch23_lib", "DEF")
    lib.define("mul_two(Tensor x) -> Tensor")
    lib.impl("mul_two", lambda t: t * 2.0, "CPU")
    print("Library single-call eager:", torch.ops.pytorch_course_ch23_lib.mul_two(x))


if __name__ == "__main__":
    main()
