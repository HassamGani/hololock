"""Build the HoloLock C++20 pybind11 extension cleanly in-place."""

from __future__ import annotations

import subprocess
import sys
import sysconfig
from pathlib import Path

import pybind11


def build() -> Path:
    here = Path(__file__).resolve().parent
    src = here / "hololock_core.cpp"
    ext = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out = here.parent / f"hololock_core{ext}"
    py_inc = sysconfig.get_path("include")
    pb_inc = pybind11.get_include()

    cmd = [
        "clang++",
        "-std=c++20",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-shared",
        "-fPIC",
        "-undefined",
        "dynamic_lookup",
        f"-I{py_inc}",
        f"-I{pb_inc}",
        str(src),
        "-o",
        str(out),
    ]
    print("Building:", " ".join(cmd))
    subprocess.check_call(cmd)
    print(f"Built {out} ({out.stat().st_size / 1024:.1f} KB)")
    return out


if __name__ == "__main__":
    build()
