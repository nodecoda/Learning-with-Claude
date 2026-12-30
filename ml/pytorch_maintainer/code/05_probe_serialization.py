#!/usr/bin/env python3
"""Probe the zip checkpoint layout and weights_only safe-global boundary."""
from __future__ import annotations

import io
import zipfile
import torch


class MyBox:
    def __init__(self, value):
        self.value = value


def main() -> None:
    buf = io.BytesIO()
    torch.save({"w": torch.ones(2)}, buf)
    raw = buf.getvalue()
    print("is_zipfile:", zipfile.is_zipfile(io.BytesIO(raw)))
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        print("zip_entries:", zf.namelist())
    print("roundtrip:", torch.load(io.BytesIO(raw), weights_only=True)["w"])

    buf = io.BytesIO()
    torch.save(MyBox(torch.tensor(3)), buf)
    raw = buf.getvalue()
    try:
        torch.load(io.BytesIO(raw))  # default is weights_only=True in this runtime
    except Exception as exc:
        print("default_load_error:", type(exc).__name__)
        print("first_line:", str(exc).splitlines()[0])

    with torch.serialization.safe_globals([MyBox]):
        obj = torch.load(io.BytesIO(raw), weights_only=True)
    print("safe_globals_roundtrip:", type(obj).__name__, obj.value)


if __name__ == "__main__":
    main()
