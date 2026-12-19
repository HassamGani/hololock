from pathlib import Path

import pybind11
from setuptools import Extension, setup

cpp = Path("src/hololock/cpp")
setup(
    ext_modules=[
        Extension(
            "hololock.hololock_core",
            sources=[str(cpp / "hololock_core.cpp")],
            depends=sorted(map(str, cpp.glob("*.hpp"))),
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-std=c++20", "-O3", "-Wall", "-Wextra", "-fvisibility=hidden", "-pthread"],
            extra_link_args=["-pthread"],
        )
    ]
)
