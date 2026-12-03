# syntax=docker/dockerfile:1.19
#
# The grader: CadQuery, gmsh, CalculiX and the frontiercad verifiers.
# It contains no agent tooling: no Claude Code, no MCP, no LLM client.
# Build from the repository root:
#   docker build --platform linux/amd64 -f docker/grader.Dockerfile -t frontiercad-grader:0.1.0 .

FROM --platform=linux/amd64 ghcr.io/astral-sh/uv:0.11.18@sha256:78bc42400d77b0678ba95765305c826652ed5431f399257271dda681d0318f03 AS uv

FROM --platform=linux/amd64 python:3.11.13-slim-bookworm@sha256:86adf8dbadc3d6e82ee5dd2c74bec2e1c2467cdad47886280501df722372d2e1

ARG DEBIAN_SNAPSHOT=20261101T000000Z

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

COPY docker/apt-snapshot.sh /usr/local/bin/apt-snapshot
RUN apt-snapshot "${DEBIAN_SNAPSHOT}" \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates libgl1 libglib2.0-0 libx11-6 libxext6 libxrender1 \
        libglu1-mesa libxcursor1 libxft2 libxinerama1 libxfixes3 libfontconfig1 libgomp1 \
        calculix-ccx \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /opt/frontiercad
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --only-group grader \
    && rm -rf /root/.cache /usr/local/bin/uv
# The locked interpreter is /opt/venv/bin/python and is always called by path; the
# system python stays first on PATH (see frontiercad.sandbox.base.IMAGE_PYTHON).
ENV PYTHONPATH=/opt/frontiercad/src

# Only what grading needs: models, geometry kernel, verifiers and grader.
COPY src/frontiercad/__init__.py src/frontiercad/canary.py src/frontiercad/
COPY src/frontiercad/geometry src/frontiercad/geometry
COPY src/frontiercad/tasks src/frontiercad/tasks
COPY src/frontiercad/verifiers src/frontiercad/verifiers
COPY docker/verify_image.py ./

RUN useradd --uid 1000 --create-home grader \
    && install -d -o grader -g grader /grading /analysis
USER grader
WORKDIR /grading
CMD ["/opt/venv/bin/python", "-m", "frontiercad.verifiers", "--help"]
