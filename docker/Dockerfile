# syntax=docker/dockerfile:1
FROM ghcr.io/jostarxiong/havln-challenge-2026@sha256:e1a0544f66beaf5218cc9df63da51b4a1a22a6bf0471ca0c2f75e81ee02a6556

WORKDIR /toolkit
RUN --mount=type=bind,source=.,target=/build-input,readonly \
    cd /build-input \
 && sha256sum -c open3d.sha256 \
 && python -m pip install --no-cache-dir --no-deps -r requirements-runtime.txt \
 && python -m venv --system-site-packages /opt/havln-spatial \
 && /opt/havln-spatial/bin/python -m pip install --no-cache-dir \
      -r requirements-spatial.txt \
      ./open3d-0.19.0-cp38-cp38-manylinux_2_31_x86_64.whl \
 && /opt/havln-spatial/bin/python -m pip check
