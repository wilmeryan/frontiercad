# Contributing

## Ground rules

- **Object-oriented, with abstract base classes.** Every extension point is an
  `abc.ABC`; implementations inherit from it. Do not use `typing.Protocol`.
- **Tests are the bar.** Code is accepted on what it does: `make test` must pass,
  including the Docker tests. Keep type hints, since they document the interfaces;
  `make typecheck` runs [ty](https://docs.astral.sh/ty/) on the package, `hard/grade.py` and the
  image scripts, and is part of `make check` and of CI. `make typecheck-all` also reports on the
  tests and the hard tasks' checks; that one is advisory.
- **Deterministic.** Anything random takes an explicit seed.
- **Tested.** Every public class has unit tests.
- **No secrets on disk.** Read credentials from environment variables. Never write
  them to an image, the repository, a log, a trajectory or a result file.
- **Public repository.** Do not add task content beyond `samples/`.

```bash
uv sync --frozen
uv run pre-commit install
make check          # ruff and the release check
make test           # Docker tests run when the images are built, otherwise skip
```

Changing anything under `src/frontiercad/verifiers` or `src/frontiercad/geometry`
changes the scorer digest, and changing the prompt templates changes the prompt hash.
`make check` will then fail on `release-check`. That is intended: scores from
different scorer code are not comparable, so such a change needs a new release file
rather than an edit to an existing one. Rebuild the images afterwards
(`make images`); the grading backend refuses an image built from different scorer
sources.

## Adding a tool

Tools live in `src/frontiercad/tools/` and run inside the sandbox.

1. Define the input as a subclass of `ToolInput` and the output as a subclass of
   `ToolOutput`. Describe each input field with `Field(description=...)`; the JSON
   schema shown to the agent is generated from it.
2. Subclass `Tool[YourInput, YourOutput]` and implement `name`, `description`,
   `input_model` and `run`. Raise `ToolError` for mistakes the agent can fix. Import
   CadQuery and other heavy modules inside `run`, so the class can be imported on a
   host without them.
3. To return images, override `images()` on the output (see `RenderOutput`).
4. Register the tool in `tools/registry.py` (`ALL_TOOL_NAMES` and `build_registry`).
5. Add tests to `tests/test_tools.py`, and rebuild the sandbox image.

```python
class CountSolidsInput(ToolInput):
    handle: str = Field(description="Handle returned by run_code.")


class CountSolidsOutput(ToolOutput):
    solids: int


class CountSolids(Tool[CountSolidsInput, CountSolidsOutput]):
    @property
    def name(self) -> str:
        return "count_solids"

    @property
    def description(self) -> str:
        return "Count the solids in a shape."

    @property
    def input_model(self) -> type[CountSolidsInput]:
        return CountSolidsInput

    def run(self, args: CountSolidsInput) -> CountSolidsOutput:
        return CountSolidsOutput(solids=self.context.handles.load(args.handle).solid_count)
```

A task only exposes the tools in its `tool_allowlist`.

## Adding a verifier

Verifiers live in `src/frontiercad/verifiers/` and run inside the grader.

1. Define a pydantic model for the parameters, with `extra="forbid"`.
2. Subclass `Verifier` and implement `name` and
   `run(candidate_step_path, hidden_dir, params) -> CheckResult`. Parse `params` with
   your model, load the candidate with `self.load_candidate(...)`, and return a
   `CheckResult` with `measured` and `expected` filled in.
3. Register it in `verifiers/registry.py`.
4. Add tests to `tests/test_verifiers.py` covering a pass, a fail and bad
   parameters.

How failures are classified matters:

- return `CheckResult(passed=False, ...)` when the part does not meet the check;
- let `CandidateError` propagate (as `load_candidate` does) when the deliverable
  itself is unusable: the grader records a failed check;
- any other exception is a verifier error. It is reported as such and never counted
  as a failed attempt, so do not catch exceptions broadly.

Geometry that more than one verifier or tool needs belongs in
`frontiercad.geometry.SolidModel`.

## Adding a sandbox backend

Backends live in `src/frontiercad/sandbox/`.

Subclass `SandboxBackend` and implement `start(task)`, `exec`, `copy_in`, `copy_out`
and `stop`. `LocalDockerBackend` and `ModalBackend` are the two examples. A backend
must:

- create a fresh sandbox from the sandbox image on every `start` and destroy it
  completely on `stop`, which must be safe to call more than once;
- start the tool server with the task's `tool_allowlist` (the image's default
  command does this when `FRONTIERCAD_TOOLS` is set), calling the image's
  interpreter by path (`IMAGE_PYTHON`) and return from `start` only
  once it answers;
- provide the two unprivileged users in `ExecUser`, and pass `env` to the one
  process being started, never to the sandbox as a whole;
- enforce CPU, memory and wall-clock limits;
- give the sandbox no network unless the harness asks for specific destinations
  through `egress_allowlist()`, and then allow only those;
- never be handed anything from a task's `hidden/` directory. The runner does not
  pass it; do not add a way to.

Test a new backend against the cases in `tests/test_sandbox.py`, including the
hidden-file and egress tests. Tests that need a paid service should be opt-in, like
the Modal ones (`make test-modal`).

## Adding a harness or a task format

- A harness subclasses `AgentHarness`: `run(task, sandbox) -> Trajectory`. Raise
  `FatalHarnessError` when the model API fails, so the runner stops without recording
  an attempt. Trajectories hold messages and counters only.
- A task packaging format subclasses `TaskSource`. Nothing else needs to change.
