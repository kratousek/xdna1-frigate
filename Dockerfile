# SPDX-License-Identifier: Apache-2.0
# Docker image of the XDNA1 detector for Frigate (ghcr.io/kratousek/xdna1-frigate). Usage: README.md, "Run it".
# Contains no models: the YOLOv9 ONNX file is mounted at /models.
ARG PYTHON=3.13-slim-trixie

FROM python:${PYTHON} AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ linux-libc-dev \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY scripts/build_runtime.sh scripts/
COPY third_party third_party
COPY xdnac/runtime xdnac/runtime
RUN scripts/build_runtime.sh

FROM python:${PYTHON}
ARG REVISION=unknown
LABEL org.opencontainers.image.title="xdna1-frigate" \
      org.opencontainers.image.description="Frigate object detection on the AMD XDNA1 NPU (Ryzen 7040 / 8040)" \
      org.opencontainers.image.source="https://github.com/kratousek/xdna1-frigate" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.revision="${REVISION}"
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*
COPY docker/requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir -r /tmp/requirements.lock && rm /tmp/requirements.lock
WORKDIR /app
COPY LICENSE NOTICE README.md ./
COPY third_party/amdxdna-shim/LICENSE.GPL-2.0 third_party/amdxdna-shim/LICENSE.iree-amd-aie \
     third_party/amdxdna-shim/README.md third_party/amdxdna-shim/
COPY xdnac xdnac
COPY --from=build /src/xdnac/runtime/libxdnac_rt.so xdnac/runtime/
RUN echo "${REVISION}" > REVISION \
 && useradd --system --uid 10001 --user-group --no-create-home --home-dir /nonexistent xdna1 \
 && mkdir -p /data /models /calib && chown 10001:10001 /data
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ORT_DISABLE_TELEMETRY=1
USER 10001:10001
VOLUME /data
EXPOSE 5555
HEALTHCHECK --interval=30s --timeout=5s --start-period=15m --retries=3 \
  CMD ["python3", "-m", "xdnac.container", "health"]
ENTRYPOINT ["python3", "-m", "xdnac.container"]
