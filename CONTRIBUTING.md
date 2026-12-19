# Contributing to HoloLock

Use Python 3.11 or newer, Python development headers and a C++20 compiler with thread support. CI uses Python 3.12 on Ubuntu and macOS.

## Build and test

From a clean checkout, run

```sh
python3 -m venv .venv
. .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export CXXFLAGS="-std=c++20 -Wall -Wextra -Werror"
python -m pip install -e '.[s3,test]' 'setuptools>=77' 'pybind11>=2.13'
hololock --help
python -m pytest -q tests
```

After editing C++ or headers, run `python src/hololock/cpp/build_ext.py` and repeat the tests. Keep regression fixtures small, deterministic and independent of network access.

## Run in Docker

The CPU image includes the CLI, native extension and S3 client. It runs as a non-root user in `/work`. Build it and check the entry point with

```sh
docker build -t hololock .
docker run --rm --cpus=4 hololock trace --help
```

To persist the [quickstart](examples/quickstart.md) results on Linux or macOS, create `outputs/` and replace the leading `hololock` in each command with

```sh
docker run --rm --cpus=4 --user "$(id -u):$(id -g)" -v "$PWD/outputs:/work/outputs" hololock
```

For local inputs, add `-v "$PWD/data:/data:ro"` before the image name and use paths under `/data` inside the container.

## Report a tracing change

Install `python -m pip install -e '.[fetch,figures,test]'` for ATLAS downloads and plots. Follow the [benchmark commands](README.md#reproduce-the-benchmark) with a fresh output directory. Keep the evaluator, baselines and crop selection fixed. Report per-scroll coverage, jumps, duplicate wraps, jump-free area and wall time with the CPU model, thread count and mesh spacing. Report held-out results separately.

Include the failure case, regression test and reproduction command in the pull request. Keep downloaded data, build products and exported meshes out of Git. Contributions are covered by the [MIT license](LICENSE).
