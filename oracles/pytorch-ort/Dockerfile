# Offline differential CI oracle: PyTorch + ONNX Runtime parity verifier
# NEVER shipped in production. Build once and push to GHCR, then reference by immutable @sha256 digest.
#
# Purpose:
#   Verifies `rtr-ml` pure-Rust `.rtrm` v2 kernels against PyTorch FP32 reference
#   and `ort` outputs on nightly / release-tag / labeled-PR differential jobs:
#     - max_abs < 1e-4 FP32 vs PyTorch on full graph (N=125k / E=868k)
#     - p99 <= 1e-5
#     - t=1 vs t=N <= 1e-6

# Pin base image by @sha256 digest before publishing to GHCR.
ARG BASE_IMAGE=python:3.12-slim-bookworm
FROM ${BASE_IMAGE}

ARG TORCH_VERSION=REPLACE_WITH_PINNED_VERSION
ARG ORT_VERSION=REPLACE_WITH_PINNED_VERSION
ARG NUMPY_VERSION=REPLACE_WITH_PINNED_VERSION

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# TODO(stage3-oracle): Install from a hash-pinned requirements.lock (uv export --frozen)
# instead of unpinned pip specs.
# RUN pip install --no-cache-dir --require-hashes -r /oracle/requirements.lock

WORKDIR /oracle
ENTRYPOINT ["python3"]
