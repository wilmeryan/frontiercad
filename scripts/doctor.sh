#!/usr/bin/env bash
# Reports what is set up for each thing the repository can do. Prints no secret values.
ok() { printf '  ok       %s\n' "$1"; }
no() { printf '  missing  %s\n' "$1"; }

echo "Tests and grading a STEP file"
command -v uv >/dev/null && ok "uv $(uv --version | cut -d' ' -f2)" || no "uv (https://docs.astral.sh/uv/)"
[ -d .venv ] && ok "environment (.venv)" || no "environment: run make install"

echo "A sandbox, for running a model or a handed-in program"
if docker info >/dev/null 2>&1; then
  ok "Docker is running"
  for image in frontiercad-sandbox frontiercad-grader; do
    docker image inspect "$image:${VERSION:-0.1.0}" >/dev/null 2>&1 && ok "image $image" || no "image $image: run make images"
  done
else
  no "Docker is not running (Modal works instead)"
fi
if [ -n "$MODAL_TOKEN_ID" ] && [ -n "$MODAL_TOKEN_SECRET" ]; then
  ok "Modal token in the environment"
elif [ -f "$HOME/.modal.toml" ]; then
  ok "Modal token in ~/.modal.toml"
else
  no "Modal token: run uv run modal token new"
fi

echo "Running a model"
[ -n "$CLAUDE_CODE_OAUTH_TOKEN" ] && ok "CLAUDE_CODE_OAUTH_TOKEN is set" || no "CLAUDE_CODE_OAUTH_TOKEN (claude-code harness): claude setup-token"
[ -n "$ANTHROPIC_API_KEY" ] && ok "ANTHROPIC_API_KEY is set" || no "ANTHROPIC_API_KEY (api harness, or another provider's key)"
exit 0
