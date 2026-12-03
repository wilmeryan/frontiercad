"""Sandbox backends: where an agent's tools and code run."""

from frontiercad.sandbox.base import (
    AGENT_WORKDIR,
    DELIVERABLE_PATH,
    IMAGE_PYTHON,
    OUTPUT_DIR,
    WORKSPACE,
    ExecResult,
    ExecUser,
    ResourceLimits,
    SandboxBackend,
    SandboxError,
    SandboxTimeoutError,
)

__all__ = [
    "AGENT_WORKDIR",
    "DELIVERABLE_PATH",
    "IMAGE_PYTHON",
    "OUTPUT_DIR",
    "WORKSPACE",
    "ExecResult",
    "ExecUser",
    "ResourceLimits",
    "SandboxBackend",
    "SandboxError",
    "SandboxTimeoutError",
]
