FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY LICENSE MANIFEST.in README.md pyproject.toml setup.py ./
COPY src/ src/
RUN CXX=g++ python -m pip install --no-cache-dir --no-compile --prefix=/install '.[s3]'

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o 10001 -g 10001 /work
COPY --from=build /install/ /usr/local/
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLOSC_NTHREADS=1 \
    PYTHONDONTWRITEBYTECODE=1
USER 10001:10001
WORKDIR /work
RUN python -c 'from hololock import fetch_data, hololock_core' && hololock --help
ENTRYPOINT ["hololock"]
CMD ["--help"]
