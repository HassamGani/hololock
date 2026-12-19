"""Build the extension in a source checkout with the wheel's compiler settings."""

import subprocess
import sys
from pathlib import Path


def build():
    root = Path(__file__).resolve().parents[3]
    subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace", "--force"],
        cwd=root,
        check=True,
    )


if __name__ == "__main__":
    build()
