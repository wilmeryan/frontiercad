# frontiercad

[![ci](https://github.com/wilmeryan/frontiercad/actions/workflows/ci.yml/badge.svg)](https://github.com/wilmeryan/frontiercad/actions/workflows/ci.yml)
[![licence](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)

**Can a frontier model do mechanical design, and can a program tell whether it did?**

frontiercad gives an AI agent a design brief and some geometry. The agent writes
[CadQuery](https://cadquery.readthedocs.io) code in a sandbox and hands in a STEP file,
or a program that produces one. A separate grader measures the result with geometry
code; no model judges anything.

![Housings one program produced at five orders it had never seen](docs/img/reducer_orders.png)

[Findings](#findings) · [Results](#results) · [The two task families](#the-two-task-families) ·
[Grading](#the-grader-is-the-hard-part) · [Try it](#try-it) ·
[Repository map](#repository-map) · [Limits](#limits)

## Findings

1. **Most ways of making a design task hard do not work.** Claude Sonnet 5.5 passed
   most of the more than twenty task designs that came before these five.
   [What did not work →](docs/what-did-not-work.md)
2. **The failures that remain are narrow.** It fails five tasks more often than it
   passes them, for two main reasons, and only one of those is about design.
   [The five tasks →](hard/README.md)
3. **The grader is the hard part.** Several early "model failures" were faults in the
   checks, and several passes were parts no engineer would accept.
   [Writing the graders →](docs/graders.md)

## Results

Claude Sonnet 5.5 at maximum effort, run through Claude Code. Each attempt had three
hours, one hand-in and no feedback from the grader. Each square is one attempt.

![Every attempt on the five tasks](docs/img/attempts.png)

| Task | Brief | Demo deliveries |
| --- | --- | --- |
| [`actuator-motor-swap-made-plain`](hard/tasks/actuator-motor-swap-made-plain) | [task.json](hard/tasks/actuator-motor-swap-made-plain/task.json) | [one fail, one pass](hard/demo/actuator-motor-swap-made-plain) |
| [`actuator-motor-swap-cable`](hard/tasks/actuator-motor-swap-cable) | [task.json](hard/tasks/actuator-motor-swap-cable/task.json) | [one pass, one fail](hard/demo/actuator-motor-swap-cable) |
| [`reducer-range-plain`](hard/tasks/reducer-range-plain) | [task.json](hard/tasks/reducer-range-plain/task.json) | [two passes](hard/demo/reducer-range-plain) |
| [`reducer-range-milled`](hard/tasks/reducer-range-milled) | [task.json](hard/tasks/reducer-range-milled/task.json) | [one pass, one fail](hard/demo/reducer-range-milled) |
| [`reducer-range-doweled`](hard/tasks/reducer-range-doweled) | [task.json](hard/tasks/reducer-range-doweled/task.json) | [two fails, one repaired](hard/demo/reducer-range-doweled) |

Every attempt and its failure reason: [hard/README.md](hard/README.md#attempts).

## The two task families

### A change order on a real assembly

<img src="docs/img/actuator.png" alt="Belt-drive actuator module with the larger motor fitted" width="340" align="right">

The assembly is a belt-drive actuator from an open-source legged robot: 47 solids, with
a moulded shell around a motor, belts, pulleys and tensioners. The change order fits a
larger motor (orange) and adds two tie rods (blue) and a cable clip. The agent hands
back the whole module with the shell reshaped to suit.

The larger motor has to move. That swings both belts and shifts everything mounted on
them. Of 315 layouts we scanned, only 8 clear everything.

<br clear="right">

**Why it is hard.** The brief says the shell is two moulded halves, each from a tool
that opens along one axis. On `made-plain` it gives no measure for that. The easiest way
to make room for the moved parts is to cut closed pockets, which neither tool half can
form.

![Why the obvious repair cannot be moulded](docs/img/mould_trap.png)

<img src="docs/img/unmouldable.png" alt="A delivered shell with the surface no tool reaches marked in red" width="200" align="right">

**Why the model failed.** Interference, seat and clearance checks all read clean on such
a part. Only a mould check, which the model has to write itself, shows the fault. On
`made-plain`, six of the seven delivered shells had gained 89 to 333 mm² of surface that
no tool reaches (red, in one of them), against 75 mm² allowed.

Measuring the fault did not always mean fixing it.
[One failing attempt](hard/demo/actuator-motor-swap-made-plain/fail_sonnet_d.rollout.jsonl)
listed it under "Known problems" and handed the part in anyway:

> **Un-mouldable surface:** my own measure gives about 298 mm², against about 251 mm² for
> today's shell. The reviewer probably also reads about 278 mm² for today's shell, so I am
> likely over its limit.

By its own measure the part was 47 mm² worse than the original. The grader reads 89 mm².

<br clear="right">

### A program that designs a part family

The job is a foot-mounted gear reducer built around a purchased gear set. The agent gets a
[design guide](hard/tasks/reducer-range-doweled/inputs/DG-07.md), a
[catalogue](hard/tasks/reducer-range-doweled/inputs/catalogue.md) and three sample
orders, and hands in a program. The program is run on five orders it never saw, and
each housing is graded on up to sixteen checks. The picture at the top of this page is
one program's output.

**Why it is hard.** The brief does not list the checks. When an earlier version did,
the model copied the list into a test suite and passed first time.

**Why the model failed.** Not on the engineering: every attempt that produced
housings produced sound ones. Fourteen of eighteen handed in nothing, because the
model kept writing single replies past the harness's 128,000-token limit before
building anything. One more handed in a correct program with a stray import that
crashes in a clean folder.

![Where the time went in a failed and a passing attempt](docs/img/reply_limit.png)

This is counted as a failure and labelled as one. It says more about pacing a long
open job than about design.

## The grader is the hard part

A check is geometry code over meshes, sample points, tolerances and a CAD kernel, and
each of those went wrong at some point. A few of the cases:

| The check said | What was true |
| --- | --- |
| 8.3 mm² of wall is under the draft limit | The wall was a 0.7° cone. The reading came from mesh triangles, not the surface. |
| A running gap is 0.286 mm, under the 0.3 asked | It was 0.300 on the exact solids. |
| Two dowel pins locate the cover | They sat 10 mm apart on a lug; the joint is 174 mm long. |
| A pipe support passes | It buckles at 0.76 of the pipe's own weight. Only deflection was checked. |
| No overlap | The CAD kernel's Boolean returns zero volume for a real 43 mm³ overlap. |

Every task now goes through a fixed routine before it is used:

- a proof part has to pass, and known short cuts have to fail;
- the proof part and one short cut are graded again on a finer mesh, and the verdicts have to hold;
- a reader with only the brief lists what will be checked, to find gaps in the brief;
- a second reader attacks the check code, looking for bad parts that pass.

After a run, every failure is confirmed on the exact solids before it counts.

The full account, with the cases where the brief itself is the problem:
[docs/graders.md](docs/graders.md). The checks: [`hard/verifiers/`](hard/verifiers/frontiercad_hard)
and [`src/frontiercad/verifiers/`](src/frontiercad/verifiers).

## What did not make a task hard

Sonnet 5.5 coped with all of these:

- requirements spread over documents with superseded revisions;
- tight numeric limits;
- no analysis tool (it wrote its own solver);
- exact manufacturing rules (it rebuilt the checker from the brief);
- a planted answer in a small search space;
- a public leaderboard of human designs;
- a whole assembly with every check listed.

Numbers for each: [docs/what-did-not-work.md](docs/what-did-not-work.md).

## Try it

```bash
make install        # locked environment: uv, Python 3.11
make doctor         # what is set up: uv, Docker, Modal, tokens
make test           # unit tests of the environment
make hard-test      # unit tests of the hard tasks' checks, about two minutes
make hard-list      # the five tasks and their demo files
make hard-demo      # grade a part the model handed in; fails the mould check, about 12 minutes
```

Grade any delivery, or run a model:

```bash
make hard-grade TASK=actuator-motor-swap-cable FILE=hard/demo/actuator-motor-swap-cable/pass_sonnet_f.step

cp .env.example .env                   # then fill in CLAUDE_CODE_OAUTH_TOKEN, from `claude setup-token`
make hard-run   TASK=reducer-range-plain MODEL=claude-sonnet-5-5 EFFORT=max
make hard-score TASK=reducer-range-plain MODEL=claude-sonnet-5-5
```

Sandboxes run in local Docker when its daemon is up and on Modal otherwise; set
`BACKEND=` to choose. Add `CHECKS=modal` to `hard-demo`, `hard-grade` or `hard-score` to run the checks in
the grader image on Modal, with no geometry work on your machine.

| To do this | You need |
| --- | --- |
| Run the tests, grade a STEP file | [uv](https://docs.astral.sh/uv/) and Python 3.11. No account. |
| Grade a handed-in program | A [Modal](https://modal.com) account (`uv run modal token new`), or Docker after `make images`. |
| Run a model through Claude Code | A Claude subscription with Claude Code, and `CLAUDE_CODE_OAUTH_TOKEN`. Plus Docker or Modal. |
| Run a model through an API | The provider's key, for example `ANTHROPIC_API_KEY`. Plus Docker or Modal. |

`make help` lists every target. The full command reference is in
[docs/usage.md](docs/usage.md).

## Repository map

| Path | What it holds |
| --- | --- |
| [`hard/`](hard) | The five tasks with hidden files, their checks, a grading command, deliveries and traces |
| [`src/frontiercad/tools`](src/frontiercad/tools), [`sandbox`](src/frontiercad/sandbox) | The tools the agent works through and the sandbox they run in (Docker or Modal) |
| [`src/frontiercad/harness`](src/frontiercad/harness), [`runner`](src/frontiercad/runner) | A tool-calling harness and a Claude Code harness; resumable rollouts |
| [`src/frontiercad/verifiers`](src/frontiercad/verifiers), [`results`](src/frontiercad/results) | The public checks, the grader, the result format |
| [`samples/`](samples) | One small task to see the format |
| [`docs/`](docs) | [Graders](docs/graders.md), [what did not work](docs/what-did-not-work.md), [usage](docs/usage.md), [task format](docs/task-card.md), [contributing](docs/contributing.md) |

## Limits

- No practising engineer or machinist has reviewed a task or a check.
- One model at one setting, six to nine attempts per task. Sister tasks on the same
  actuator passed, and Claude Opus 5.5 passed most attempts on both actuator tasks.
- The reducer failures depend on the harness's reply limit.
- The five tasks are published whole, so they are a worked example, not a held-out
  measurement.

## Licence

Apache-2.0; see [LICENSE](LICENSE). The actuator geometry under `hard/` comes from the
Open Dynamic Robot Initiative under BSD 3-Clause
([hard/LICENSE-ODRI.txt](hard/LICENSE-ODRI.txt)).
