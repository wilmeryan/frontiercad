# frontiercad

frontiercad is a physical-engineering benchmark for AI agents. An agent is given a
design brief and some input geometry, designs a CAD part by writing
[CadQuery](https://cadquery.readthedocs.io) code through a small set of tools inside a
sandbox, and hands in a STEP file. A separate grader then scores that STEP file with
programmatic geometric checks. Nothing is judged by a model and nothing is judged by
eye.

This repository holds the whole public side of the benchmark: the tools, the
sandbox, the verifiers and grader, two harnesses, the runner, the result format, and
one sample task. The scored task set is distributed separately
([docs/access.md](docs/access.md)).

## What it measures

Whether an agent can turn a written engineering requirement into geometry that
actually satisfies it:

- reading requirements off provided parts (hole patterns, mating faces, keep-outs)
  instead of being told the numbers;
- producing a valid, closed solid inside an envelope;
- meeting hard constraints that pull against each other, such as a mass cap, a
  minimum of material, and clearance to a mating part;
- checking its own work with measurements and renders before handing in.

A task is passed only if every hard gate passes, so the score is all-or-nothing per
attempt. The headline numbers are pass@1 and pass@n over the task set.

## Quick start

Requirements: Linux or macOS, [uv](https://docs.astral.sh/uv/), Python 3.11, and either
Docker or a Modal account ([Running on Modal](#running-on-modal)).

```bash
uv sync --frozen            # locked environment, including dev tools
make images                 # build frontiercad-sandbox and frontiercad-grader
make verify-images          # box -> STEP -> volume self-test inside both images
make check                  # ruff and the release check
make test                   # unit tests, plus Docker tests when the images exist
```

Run the sample task with Claude Code as the agent, then score what it handed in:

```bash
export CLAUDE_CODE_OAUTH_TOKEN=...      # from `claude setup-token`; never written anywhere
uv run frontiercad run --source samples --harness claude-code --model sonnet --n 2
uv run frontiercad score --source samples \
    --deliverables runs/samples__claude-code__sonnet/deliverables --out results.json
uv run frontiercad validate-results results.json
```

`run` is resumable: interrupt it, or let it stop on a usage limit, and the same
command picks up at the first rollout that has no record.

## Architecture

```
                 host                                   containers
 ┌──────────────────────────────────┐
 │ TaskSource  (DirectorySource,    │   inputs/ only    ┌──────────────────────────┐
 │              BundleSource)       │ ────────────────▶ │ sandbox (one per rollout)│
 │ Runner ── AgentHarness           │   exec / copy     │  MCP tool server         │
 │   │        (ApiHarness,          │ ◀───────────────▶ │  agent's CadQuery code   │
 │   │         ClaudeCodeHarness)   │                   │  [Claude Code]           │
 │   ▼                              │                   └──────────────────────────┘
 │ rollouts.jsonl + deliverables/   │
 │                                  │  STEP + hidden/   ┌──────────────────────────┐
 │ Scorer ── GradingBackend         │ ────────────────▶ │ grader (no network)      │
 │   ▼                              │ ◀──── report ──── │  verifiers + Grader      │
 │ results.json ── ResultValidator  │                   └──────────────────────────┘
 └──────────────────────────────────┘
```

| Package | What it holds |
| --- | --- |
| `frontiercad.tasks` | `Task`, `GraderConfig` and the `TaskSource` implementations. The on-disk format is private to this package. |
| `frontiercad.tools` | The `Tool` base class, the twelve tools, and the FastMCP server that runs in the sandbox. |
| `frontiercad.sandbox` | `SandboxBackend`, `LocalDockerBackend` and `ModalBackend`; the egress proxy. |
| `frontiercad.harness` | `AgentHarness`, `ApiHarness` (standard), `ClaudeCodeHarness`, the standard prompt. |
| `frontiercad.runner` | Sequential, resumable rollouts; the run directory format. |
| `frontiercad.geometry` | The measurement kernel shared by tools and verifiers. |
| `frontiercad.verifiers` | `Verifier`, the thirteen verifiers, `Grader`, the scorer digest. |
| `frontiercad.results` | Grading backends, `Scorer`, the result file schema, releases, validation. |

Every extension point is an abstract base class; see
[docs/contributing.md](docs/contributing.md) for how to add a tool, a verifier or a
sandbox backend.

### Isolation

- **Hidden files never enter a sandbox.** The runner copies a task's `inputs/` and
  nothing else. `tests/test_sandbox.py` proves it on a real container by name,
  content hash and text search; `tests/test_runner.py` proves it at the runner level.
- **The grader has no network and no agent tooling.** The grader image contains the
  verifiers and their dependencies only, and each candidate is graded in a fresh
  container started with `--network none`.
- **Credentials stay in memory.** Secrets are read from environment variables on the
  host. The Claude Code token is passed to the `claude` process alone when it is
  started; it is not a container variable, not in the image, and not written to any
  file. The agent's own code runs as a different Unix user and cannot read it.
  Records are scrubbed of known secret values before they are written.
- **Sandbox egress is restricted.** With the standard harness the sandbox has no
  network at all. With the Claude Code harness the sandbox sits on an internal
  Docker network whose only exit is a proxy that tunnels to `api.anthropic.com:443`
  and refuses everything else; only the agent user is told where the proxy is.

Known limits of the isolation are listed in the
[task card](docs/task-card.md#known-limitations).

## Running the standard harness

The standard harness (`--harness api`) is a plain tool-calling loop over an LLM API
through [LiteLLM](https://docs.litellm.ai), so it works with any provider LiteLLM
supports. It enforces the task's turn limit and output-token budget and tells the
model both limits, and how much of each is used, every round. Results reported for a
release should use this harness unless they say otherwise.

```bash
export ANTHROPIC_API_KEY=...            # or the variable your provider uses
uv run frontiercad run --source samples --harness api \
    --model anthropic/claude-sonnet-5-5 --n 2
```

Useful options: `--effort` (reasoning effort), `--seed` (run seed; each rollout's
seed is derived from it), `--out` (run directory), `--cpus`, `--memory-gb`,
`--wall-clock-s` (per-sandbox limits). Rollouts run strictly one at a time.

A run directory looks like this:

```
runs/<bundle>__<harness>__<model>/
    rollouts.jsonl                 one record per finished rollout
    deliverables/
        manifest.json              what produced these files
        <task-id>/attempt_1.step
        <task-id>/attempt_2.step
```

## Running on Modal

Sandboxes and grading can run on [Modal](https://modal.com) instead of the local
Docker daemon. Install the extra, authenticate once, and add `--backend modal`:

```bash
uv sync --frozen --extra modal          # the dev environment already includes it
uv run python -m modal token new        # or set MODAL_TOKEN_ID / MODAL_TOKEN_SECRET
uv run frontiercad run --source samples --harness claude-code --model sonnet --n 2 \
    --backend modal
uv run frontiercad score --source samples --backend modal \
    --deliverables runs/samples__claude-code__sonnet/deliverables --out results.json
```

By default Modal builds the two images from `docker/*.Dockerfile` in your checkout
(slow the first time, cached afterwards). To use published images instead, pass a
registry reference with `--sandbox-image` / `--grader-image`. `--modal-app` picks the
Modal app the sandboxes are created under (default `frontiercad`).

What is the same and what differs from the Docker backend:

- Hidden files still never enter a sandbox, each rollout still gets a fresh sandbox,
  and grading still runs with the network blocked and checks the scorer digest.
- Egress uses Modal's own controls: `block_network` for the standard harness, and a
  domain allowlist containing only `api.anthropic.com` for the Claude Code harness.
- Modal starts processes as root, so the backend drops to the unprivileged `sandbox`
  and `agent` users itself on every command, with no way back to root.
- The Claude Code token is still given to the `claude` process alone, but it travels
  through Modal's API to get there.

The command that drives the run (`frontiercad run`) executes wherever you start it
and keeps the run directory there, so resume works the same way.

## Running with Harbor

Labs that already run agents through [Harbor](https://harborframework.com) can run
the benchmark with their own agent. Export the tasks as Harbor task directories:

```bash
uv run frontiercad export-harbor --source samples --out harbor-tasks
harbor run -p harbor-tasks/plate-hole-pattern -a oracle -n 1        # checks the setup
harbor run -p harbor-tasks -a claude-code -m <model> -n 3
```

Each exported task is self-contained: it carries the build context of both images,
so Harbor builds them itself on any of its environments (`-e docker`, `-e modal`,
...). Pass `--sandbox-image` and `--grader-image` to base the tasks on published
images instead.

- The agent's container holds the task's input files and the CAD tools, offered as
  an MCP server the agent launches over stdio. The agent hands in by writing
  `/workspace/out/result.step`.
- Grading runs in a separate container built from the task's `tests/` folder, with
  no network. Hidden files exist only there. The reward is the grader's score
  (1.0 or 0.0); a verifier error produces no reward, so the trial counts as errored.
- The exported directories contain the hidden files and the reference solution.
  Treat them like a bundle: do not publish them.

A Harbor run is a different condition from `frontiercad run`. Harbor agents have a
shell in the sandbox and whatever network access the job gives them; the harnesses in
this repository work through the task's tools alone, with turn and token limits.
Report which one produced a result.

## Scoring deliverables from your own harness

Scoring is separate from running and only needs STEP files. Lay them out as

```
my-deliverables/
    <task-id>/attempt_1.step
    <task-id>/attempt_2.step
```

and run

```bash
uv run frontiercad score --source <task dir or bundle> --deliverables my-deliverables \
    --out results.json --model <model name> --harness <your harness name> --n 2
```

An attempt with no file counts as a failed attempt. If your harness used limits
other than the tasks' own, pass `--max-turns` and `--max-output-tokens` so the result
file says so. Grading runs in the grader image; build it first with `make images`.

## Reporting results

1. Run every task of a released bundle with the limits of that release
   (`releases/<version>.json`).
2. Score with an unmodified checkout of the matching version, then run
   `frontiercad validate-results results.json`. It checks the file against the
   schema and against the release: benchmark version, bundle checksum, scorer
   digest and limits must all match.
3. Report pass@1 and pass@n together with the model, harness, effort and number of
   attempts, and publish the result file. Say so plainly if you used a harness
   other than the standard one.
4. To add a result to `baselines/`, open a pull request with the result file.

Please do not publish task content from the gated set, and keep the canary string
([task card](docs/task-card.md#canary-string)) with any benchmark data you store.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
