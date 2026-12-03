# frontiercad

Experiments in evaluating a frontier model on mechanical design, and in what it takes
to grade that kind of work with a program.

[Results](#results) · [The two task families](#the-two-task-families) ·
[Grading](#the-grader-is-the-hard-part) · [What did not work](#what-did-not-make-a-task-hard) ·
[Try it](#try-it) · [Repository map](#repository-map)

An agent gets a design brief and some geometry, writes
[CadQuery](https://cadquery.readthedocs.io) code in a sandbox, and hands in a STEP file
or a program. A separate grader checks it with geometric measurements. No model judges
anything.

Three findings:

1. **Most ways of making a design task hard do not work.** Claude Sonnet 5.5 passed
   most of more than twenty task designs. [What did not work →](docs/what-did-not-work.md)
2. **The failures that remain are narrow.** Five tasks are failed more often than
   passed, for two reasons, and only one is about design. [The five tasks →](hard/README.md)
3. **The grader is the hard part.** Several early "model failures" were faults in the
   checks, and several passes were parts no engineer would accept.
   [Writing the graders →](docs/graders.md)

## Results

Claude Sonnet 5.5, maximum effort, through Claude Code. Three hours and one hand-in
per attempt, no feedback from the grader. Each square is one attempt.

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

A belt-drive actuator from an open-source legged robot: 47 solids, a moulded shell
round a motor, belts, pulleys and tensioners. The order fits a larger motor (orange),
adds two tie rods (blue) and a cable clip. The agent hands back the whole module with
the shell reshaped.

The larger motor has to move, which swings both belts and moves everything on them.
Only 8 of 315 scanned layouts clear everything.

<br clear="right">

**Why it is hard.** The brief says the shell is two moulded halves, each from a tool
that opens along one axis, and gives no measure for it. The repairs the swap forces
are easiest to cut as closed pockets, which neither tool half can form.

![Why the obvious repair cannot be moulded](docs/img/mould_trap.png)

<img src="docs/img/unmouldable.png" alt="A delivered shell with the surface no tool reaches marked in red" width="200" align="right">

**Why the model failed.** Its own interference, seat and clearance checks read clean
on such a part. Only a mould check it had to write itself would show the fault. Six
of seven delivered shells had gained 89 to 333 mm² of surface no tool reaches (red, in
one of them), against 75 allowed. When it did measure, it measured low. From
[one failing attempt's report](hard/demo/actuator-motor-swap-made-plain/fail_sonnet_d.rollout.jsonl):

> Un-mouldable surface: my own measure gives about 298 mm², against about 251 mm² for
> today's shell.

The exact reading for that part is 89 mm² over, not 47.

<br clear="right">

### A program that designs a part family

![Housings one program produced at the five unseen orders](docs/img/reducer_orders.png)

A foot-mounted gear reducer round a purchased gear set. The agent gets a
[design guide](hard/tasks/reducer-range-doweled/inputs/DG-07.md), a
[catalogue](hard/tasks/reducer-range-doweled/inputs/catalogue.md) and three sample
orders, and hands in a program. The program is run on five orders it never saw, and
each housing is graded on up to sixteen checks. The picture is one program's output.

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

What came out of it is a fixed routine: a proof part and short cuts, a re-grade on a
finer mesh, a brief-only audit, an adversarial review of the check code, and every
failure confirmed on the exact solids before it counts.

The full account, with the cases where the brief itself is the problem:
[docs/graders.md](docs/graders.md). The checks: [`hard/verifiers/`](hard/verifiers/frontiercad_hard)
and [`src/frontiercad/verifiers/`](src/frontiercad/verifiers).

## What did not make a task hard

Documents with superseded revisions, tight numeric limits, withholding the analysis
tool (it wrote its own solver), exact manufacturing rules (it rebuilt the checker from
the brief), planted answers, a human leaderboard, and a whole assembly with every
check listed. Sonnet passed all of these. Numbers for each:
[docs/what-did-not-work.md](docs/what-did-not-work.md).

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

Sandboxes run in local Docker when its daemon is up and on Modal otherwise; `BACKEND=`
overrides.
Add `CHECKS=modal` to `hard-demo`, `hard-grade` or `hard-score` to run the checks in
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
