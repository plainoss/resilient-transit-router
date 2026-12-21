# syntax=docker/dockerfile:1.7
# Standalone Phase A C++23 sidecar pinning motis-project/nigiri @ 6606beada78f.
# Zero LOC modified in nigiri.

FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
ARG NIGIRI_COMMIT=6606beada78f4ab8d69c6987002aaa59da9566aa
ARG BUILD_JOBS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      clang \
      cmake \
      curl \
      git \
      ninja-build \
      pkg-config \
      python3 \
      zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# Work around motis-project/nigiri cmake/pkg.cmake SSH URLs (git@github.com:...)
RUN git config --global url."https://github.com/".insteadOf "git@github.com:"

WORKDIR /src
COPY services/nigiri-gateway /src/services/nigiri-gateway

# Pre-clone nigiri at pinned commit (read-only upstream source; deps populated by pkg -l)
RUN git clone https://github.com/motis-project/nigiri.git /src/nigiri \
    && git -C /src/nigiri checkout "${NIGIRI_COMMIT}" \
    && test "$(git -C /src/nigiri rev-parse HEAD)" = "${NIGIRI_COMMIT}"

ENV CC=clang
ENV CXX=clang++

RUN cmake -S /src/services/nigiri-gateway -B /build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DNIGIRI_GATEWAY_WITH_NIGIRI=ON \
      -DNIGIRI_SOURCE_DIR=/src/nigiri \
      -DNIGIRI_GATEWAY_BUILD_TESTS=ON \
    && cmake --build /build --target nigiri-gateway nigiri-gateway-tests -j "${BUILD_JOBS}" \
    && ctest --test-dir /build --output-on-failure

FROM ubuntu:24.04 AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      libstdc++6 \
      zlib1g \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /build/nigiri-gateway /usr/local/bin/nigiri-gateway

ENV NIGIRI_GATEWAY_BIND=0.0.0.0
ENV NIGIRI_GATEWAY_PORT=8090
EXPOSE 8090

ENTRYPOINT ["/usr/local/bin/nigiri-gateway"]
