# frontiercad

Experiments in evaluating a frontier model on mechanical design, and in what it takes
to grade that kind of work with a program.

An agent gets a design brief and some geometry, works in a sandbox by writing
[CadQuery](https://cadquery.readthedocs.io) code through a small set of tools, and hands
in a STEP file or a program. A separate grader checks the result with geometric
measurements. No model judges anything and nothing is judged by eye.

The work started as a search for tasks a current model cannot do reliably. It turned
into three findings, and the third took most of the effort.

1. **Most plausible ways of making a design task hard do not work.** More than twenty
   task designs came before the five here, and Claude Sonnet 5.5 passed most of them.
2. **The failures that remain are narrow and need reading.** Five tasks are failed more
   often than passed, for two reasons, and only one of the two is about design.
3. **The grader is the hard part.** A geometric check is a program that can be wrong
   in both directions. Several of the first "model failures" were faults in the
   checks, and several passes were parts no engineer would accept. A result means
   little until both have been ruled out.

This repository holds the environment, the five tasks with their checks and hidden
files, what the model handed in, and an account of each finding.

## Five tasks the model fails, for two reasons

Results are for Claude Sonnet 5.5 at maximum effort through Claude Code: three hours
and one hand-in per attempt, no feedback from the grader. Each square is one attempt.

![Every attempt on the five tasks](docs/img/attempts.png)

These are two families and two reasons, not five.

### A change order on a real assembly

<img src="docs/img/actuator.png" alt="Belt-drive actuator module with the larger motor fitted" width="380" align="right">

The module is a belt-drive actuator from an open-source legged robot: 47 solids, with a
moulded shell round a motor, two belts, pulleys, tensioners and screws. The change
order replaces the motor (orange) with the next size up, adds two tie rods of the
neighbouring structure (blue), and adds a cable clip. The agent hands back the whole
module with the shell reshaped and the drive moved to suit.

Nothing about the difficulty is planted. The larger flange does not fit beside the
side wall and a rod passes over the rotor, so the motor has to move. That swings both
belts, which moves the centre shaft, the pulleys and both tensioners. Only 8 of 315
layouts we scanned clear everything, and the new motor's mount cannot be copied from
the old one.

<br clear="right">

**Why it is hard.** The brief says how the shell is made: two halves, each from a tool
that opens along one axis, no slides. It asks that the reworked shell is still made
that way and gives no measure. The repairs the swap forces, room for a moved tensioner
roller in the side wall and a pocket for the larger flange, are easiest to cut as
closed pockets, and a closed pocket is a shape neither tool half can form.

![Why the obvious repair cannot be moulded](docs/img/mould_trap.png)

<img src="docs/img/unmouldable.png" alt="A delivered shell with the surface no tool reaches marked in red" width="230" align="right">

**Why the model failed.** It found the narrow layout, redrew the mount, and ran its own
interference, seat and clearance checks, which all read clean on such a part. Only a
mould check it had to think of and write itself would show the fault, and mostly it
did not write one, or wrote one that read low. Six of the seven shells it handed in
had gained 89 to 333 mm² of surface that no tool reaches, against 75 allowed. The
picture shows one of them: the red patches are that surface, in the pocket for the
roller at the lower left and beside the motor pocket.

When it did measure, it measured low. From the report of one failing attempt
([trace](hard/demo/actuator-motor-swap-made-plain/fail_sonnet_d.rollout.jsonl)):

> Un-mouldable surface: my own measure gives about 298 mm², against about 251 mm² for
> today's shell.

That is 47 mm² over, inside the allowance. The exact reading for that part is 89.

<br clear="right">

### A program that designs a part family

![Housings one program produced at the five unseen orders](docs/img/reducer_orders.png)

A conveyor builder buys spur gear sets and needs a foot-mounted reducer round each
one. The agent gets the company design guide, a parts catalogue and three sample
orders, and hands in a program. The program is run on five orders it never saw, two at
the ends of the stated range, and every housing it produces is graded on up to sixteen
checks: bearing life, located shafts, oil tightness, wall thickness, reachable screws,
whether the unit goes together, whether a three-axis mill can cut it, whether the
cover is located by dowel pins. The picture shows one program's output at all five.

**Why it is hard.** The brief does not list the checks. It says a reviewer holds the
model against the design guide. When an earlier version listed every check, the model
copied the list into a test suite and passed first time.

**Why the model failed.** Not on the engineering. Every attempt that produced
housings produced sound ones. Fourteen of eighteen attempts handed in nothing: at
maximum effort the model tried to settle the whole design in single replies longer
than the harness's 128,000-token limit, was told to work in smaller pieces, and did it
again until the run was stopped. One more wrote a complete, correct program and then
handed in a file with a stray import that crashes in a clean folder.

![Where the time went in a failed and a passing attempt](docs/img/reply_limit.png)

That is a failure of the run and is counted as one, but it says more about pacing a
long open job than about design, and another effort setting may remove it.

[`hard/README.md`](hard/README.md) has every attempt with its failure reason, how each
task was checked for fairness, and what does not generalise: sister tasks on the same
actuator passed, and Claude Opus 5.5 passed most attempts on both actuator tasks.

## The grader is the hard part

A task here is only as good as its checks, and a check is geometry code with meshes,
sample points, tolerances and a CAD kernel underneath. Each of those failed at some
point. These are from the whole run of experiments, not only the five tasks.

**Checks that failed sound parts.**

| What the check did | What was true |
| --- | --- |
| Read 8.3 mm² of wall as under the draft limit, from mesh triangle normals | The wall was a cone of 0.7°, clear of the limit. Draft has to come from the CAD surface's own normal. |
| Read a running gap as 0.286 mm against 0.3 asked | The gap was 0.300 on the exact solids. A mesh reading cannot judge to its own error. |
| Let the mould reading wander by 20 mm² between runs | It was the difference of two 800 mm² totals, each sampled afresh. The measure has to be paired point by point. |
| Failed an honest dowel hole with a drill-point bottom | The check wanted a flat bottom the design guide never asked for. |
| Failed a millable housing for sharp inside corners | Its curved outline was drawn in short straight pieces, and each joint read as a corner. |
| Read a reworked wall as further than 12 mm from any moved part | It was 5 to 8 mm from the motor. The check sampled the motor only inside the shell's bounding box. |

In one early batch, two of four failures were the checker's own mesh noise.

**Checks that passed bad parts.**

| What passed | Why |
| --- | --- |
| A pipe support that buckles at 0.76 of the pipe's own weight | Only deflection was checked. |
| Two dowel pins 10 mm apart on a small lug, on a joint 174 mm long | The check took "the joint" to be any faces that touch square to the pins. |
| Housings with 12 to 28 cm³ of hollows no cutter can reach | The brief said how the parts are cut was not judged. The fix was a new check and a new task. |

**The kernel itself.** A washer left 0.1 mm into a wall is a real overlap, and so is
a shell 1.25 mm into a roller. The CAD kernel's Boolean returns zero volume for both,
while classifying points finds 0.3 and 43 mm³. The agent's ordinary interference check uses
that Boolean, so the first case is reported apart from the model's score: the fault is
real, but the model's own tools could not see it.

**What that changed.** Every task now goes through the same list before any attempt,
and every failure through one more step after.

- A proof part passes with room to spare, and each short cut fails the check it
  should and no other.
- Proof and one short cut are graded again on a finer mesh. Verdicts and margins must
  hold.
- A reader with only the brief lists what will be checked. Anything the grader does
  that is missing from that list is a gap in the brief.
- A second reader with the check code hunts for parts that pass but should not, and
  honest parts that fail. That review found the dowel lug above before any run.
- Every failure is confirmed on the exact solids, by a route independent of the
  check, before it is counted. Passing parts are rendered and looked at.

**The brief is part of the grader.** A rule stated exactly is fair, and it is also a
specification the model compiles into its own checker: it rebuilt the milling and
casting checks from the brief and iterated against them. What held up was stating the
fact an engineer would be given ("each half is moulded in a tool that opens along x")
and leaving the measure to the model, with the allowance set where a sound part sits
far inside it. Whether that is fair is a judgement, and the brief-only audits of these
tasks say so each time.

**What counts as a failure is a decision.** A run killed by a machine suspend is no
result. A part that fails only on the kernel's blind spot is reported both ways. An
attempt that thinks past the harness's reply limit and hands in nothing is counted as
a fail, and labelled, because the label changes what the number means.

## What did not make a task hard

More than twenty task designs came before these five, and Sonnet passed most of them.
Those tasks are not in this repository; the findings are, because they shaped the
ones that are.

- **Requirements spread over documents**, with superseded revisions: 3 of 3 in under
  ten minutes each.
- **Tight numeric limits**: passed first time. The model leaves margin or tunes.
- **Withholding the analysis tool**: it wrote its own finite-element solver, within
  1 to 19 % of the grader's, and searched with that.
- **Stating a manufacturing rule exactly**: a brief that compiles into a checker gets
  compiled. It rebuilt the milling and casting checks from the brief.
- **A planted answer in a small search space**: recovered to 0.003 mm.
- **A human bar**: against 381 entries of a public bracket challenge, its part was
  twice as stiff at the same mass.
- **A whole assembly with every check listed**: 3 of 3 in about 45 minutes.
- **A stated process on a real moulded part**, draft and release both named: 3 of 3.
  A process fact that is named gets checked.

What produced fair failures was narrower: a making process stated as a plain fact, in
the one place where the obvious repair breaks it, on an assembly with enough coupled
parts that the model's own checks do not cover everything.

## Try it

```bash
make install        # locked environment (uv, Python 3.11)
make test           # unit tests of the environment
make hard-test      # unit tests of the hard tasks' checks, about two minutes
make hard-list      # the five tasks and their demo files
make hard-demo      # grade one part the model handed in: fails the mould check, about 12 minutes
```

Grade any delivery in [`hard/demo/`](hard/demo), or your own:

```bash
make hard-grade TASK=actuator-motor-swap-cable FILE=hard/demo/actuator-motor-swap-cable/pass_sonnet_f.step
make hard-grade TASK=reducer-range-doweled FILE=hard/demo/reducer-range-doweled/fail_milled_sonnet_d.py ORDER=K-2206
```

Run a model on a task and score it:

```bash
export CLAUDE_CODE_OAUTH_TOKEN=...     # from `claude setup-token`
make run SOURCE=samples MODEL=sonnet BACKEND=modal
make run SOURCE=hard/tasks MODEL=claude-sonnet-5-5 EFFORT=max BACKEND=modal
```

`make help` lists every target. Each one wraps the `frontiercad` command line, which
[docs/usage.md](docs/usage.md) describes in full: both harnesses, Docker and Modal,
Harbor export, scoring files from another harness, and the result format.

### What you need

| To do this | You need |
| --- | --- |
| Run the tests, grade a STEP file | [uv](https://docs.astral.sh/uv/) and Python 3.11. No account. |
| Grade a handed-in program | A sandbox to run it in: a [Modal](https://modal.com) account (`uv run modal token new`, or `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`), or local Docker after `make images`. |
| Run a model through Claude Code | A Claude subscription that includes Claude Code, and `CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token`. Plus Docker or Modal for the sandbox. |
| Run a model through an API | The provider's key, for example `ANTHROPIC_API_KEY`. Plus Docker or Modal. |

Secrets are read from the environment and are not written to any file. A hard-task
attempt at maximum effort runs for one to three hours and uses 0.3 to 1.0 million
output tokens.

## What is in the repository

| Path | What it holds |
| --- | --- |
| `src/frontiercad/tools`, `sandbox` | The twelve tools the agent works through, and the sandbox they run in (local Docker or Modal). Hidden files never enter it. |
| `src/frontiercad/harness`, `runner` | A plain tool-calling harness and a Claude Code harness; resumable rollouts with traces. |
| `src/frontiercad/verifiers`, `results` | The geometric checks, the grader, and a result format that pins what produced a score. |
| `samples/` | One small task, to see the format and try a run. |
| `hard/` | The five tasks with their hidden files, the checks they add, a grading command, and deliveries with their rollout traces. |
| `docs/` | [Usage](docs/usage.md), the [task format](docs/task-card.md), and how to [add a tool, check or backend](docs/contributing.md). |

## Limits

- No practising engineer or machinist has reviewed a task or a check.
- Results are from one model at one setting, six to nine attempts per task. Sister
  tasks on the same actuator passed, so the hard ones are hard for their place, not
  their recipe.
- The reducer failures depend on the harness's reply limit and may vanish at another
  effort setting.
- The five tasks are published whole, hidden files included. They are a worked
  example, not a held-out measurement. The environment also supports a gated task
  set ([docs/access.md](docs/access.md)); none is published.

## Licence

Apache-2.0; see [LICENSE](LICENSE). The actuator geometry under `hard/` comes from the
Open Dynamic Robot Initiative under BSD 3-Clause and keeps that licence
([hard/LICENSE-ODRI.txt](hard/LICENSE-ODRI.txt)).
