# Offline differential CI oracle: motis-project/nigiri @ 6606beada78f4ab8d69c6987002aaa59da9566aa
# NEVER shipped in production. Build once and push to GHCR, then reference by immutable @sha256 digest.
#
# Reproducible deps/ pinning guidance:
#   Do NOT download unpinned `motis-project/pkg/releases/latest` at CI runtime.
#   Instead:
#     1. Pre-clone `motis-project/nigiri` at commit `6606beada78f4ab8d69c6987002aaa59da9566aa`.
#     2. Vendor or record the exact commit SHA of every submodule/package fetched by `pkg -l`
#        (plus the exact SHA-256 of the `pkg` binary itself) into a locked `deps/` archive.
#     3. Pass `-DNIGIRI_SOURCE_DIR=/opt/nigiri` and `NIGIRI_DEPS_DIR=/opt/nigiri-deps`
#        (or mount a read-only pre-populated `deps/` layer) so CI builds deterministically.

# Pin base image by @sha256 digest before publishing to GHCR.
ARG BASE_IMAGE=debian:bookworm-slim
FROM ${BASE_IMAGE} AS builder

ARG NIGIRI_COMMIT=6606beada78f4ab8d69c6987002aaa59da9566aa
ARG PKG_VERSION=REPLACE_WITH_PINNED_TAG
ARG PKG_SHA256=REPLACE_WITH_PINNED_SHA256

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        git \
        ninja-build \
    && rm -rf /var/lib/apt/lists/*

# Rewrite SSH URLs used inside nigiri's `.pkg` manifest to HTTPS without patching nigiri source.
RUN git config --system url."https://github.com/".insteadOf "git@github.com:"

WORKDIR /opt
RUN git clone https://github.com/motis-project/nigiri.git /opt/nigiri \
    && git -C /opt/nigiri checkout --detach "${NIGIRI_COMMIT}" \
    && test "$(git -C /opt/nigiri rev-parse HEAD)" = "${NIGIRI_COMMIT}"

# TODO(stage2-oracle): Populate /opt/nigiri/deps from a pinned deps/ lockfile/tarball
# verified by SHA-256 (avoiding unpinned motis-project/pkg/releases/latest), then build
# the differential oracle CLI target with Ninja.
#
# Example:
#   curl -fsSL "https://github.com/motis-project/pkg/releases/download/${PKG_VERSION}/pkg" -o /usr/local/bin/pkg
#   echo "${PKG_SHA256}  /usr/local/bin/pkg" | sha256sum -c -
#   chmod +x /usr/local/bin/pkg
#   cd /opt/nigiri && pkg -l

FROM ${BASE_IMAGE} AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libstdc++6 tzdata \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /oracle
COPY --from=builder /opt/nigiri /opt/nigiri
ENTRYPOINT ["/bin/bash"]
