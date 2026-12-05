# Build
FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ca-certificates git xz-utils && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DHVE_BUILD_TESTS=OFF \
 && cmake --build build --target hve_server -j"$(nproc)"

# Run
FROM ubuntu:24.04
RUN useradd --system --uid 10001 hve && mkdir -p /data && chown hve /data
COPY --from=build /src/build/hve_server /usr/local/bin/hve_server
USER hve
ENV HVE_BIND=0.0.0.0:8080 HVE_DATA_DIR=/data
VOLUME /data
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=2s CMD ["/bin/sh", "-c", "exec 3<>/dev/tcp/127.0.0.1/8080 && printf 'GET /health HTTP/1.0\r\n\r\n' >&3 && grep -q ok <&3"]
ENTRYPOINT ["/usr/local/bin/hve_server"]
