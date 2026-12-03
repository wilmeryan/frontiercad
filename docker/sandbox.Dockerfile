# syntax=docker/dockerfile:1.19
#
# The agent sandbox: CadQuery, the frontiercad tool server and Claude Code.
# Build from the repository root:
#   docker build --platform linux/amd64 -f docker/sandbox.Dockerfile -t frontiercad-sandbox:0.1.0 .
#
# Every version is pinned: base images by digest, system packages by a dated Debian
# snapshot, Python packages by uv.lock, Claude Code by exact version.

FROM --platform=linux/amd64 ghcr.io/astral-sh/uv:0.11.18@sha256:78bc42400d77b0678ba95765305c826652ed5431f399257271dda681d0318f03 AS uv
FROM --platform=linux/amd64 node:22.23.4-bookworm-slim@sha256:5ec23b7c622b00547753bc6ffd78085dd868a68aeb41c8e0a1418f033e13d96d AS node

FROM --platform=linux/amd64 python:3.11.13-slim-bookworm@sha256:86adf8dbadc3d6e82ee5dd2c74bec2e1c2467cdad47886280501df722372d2e1

ARG DEBIAN_SNAPSHOT=20261101T000000Z
ARG CLAUDE_CODE_VERSION=2.1.321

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
    && rm -rf /var/lib/apt/lists/*

# Node.js runtime for Claude Code.
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && npm install --global --no-fund --no-audit "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}" \
    && npm cache clean --force \
    && claude --version

# Python dependencies, exactly as locked.
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /opt/frontiercad
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --only-group sandbox \
    && rm -rf /root/.cache
# The locked interpreter is /opt/venv/bin/python and is always called by path; the
# system python stays first on PATH (see frontiercad.sandbox.base.IMAGE_PYTHON).
ENV PYTHONPATH=/opt/frontiercad/src

# Only the tool server and the geometry kernel. No task data, no verifiers and no
# solver: a task that offers analysis does so through the analyse tool, which is served
# from a container of its own so that its use can be counted.
COPY src/frontiercad/__init__.py src/frontiercad/
COPY src/frontiercad/geometry src/frontiercad/geometry
COPY src/frontiercad/tools src/frontiercad/tools
COPY src/frontiercad/sandbox/egress_proxy.py docker/verify_image.py ./

# Two unprivileged users: `sandbox` runs the tool server and the agent's code and owns
# /workspace; `agent` runs the agent process (Claude Code) in an empty directory.
RUN useradd --uid 1000 --create-home sandbox \
    && useradd --uid 1001 --create-home agent \
    && install -d -o sandbox -g sandbox /workspace /workspace/out /var/lib/frontiercad/handles \
    && install -d -o agent -g agent /home/agent/work

USER sandbox
WORKDIR /workspace
EXPOSE 8765
CMD ["/opt/venv/bin/python", "-m", "frontiercad.tools.server"]
