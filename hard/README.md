# Five tasks Claude Sonnet 5.5 fails more often than it passes

These are five frontiercad tasks on which Claude Sonnet 5.5, at maximum effort, passed
fewer than half of at least six attempts. Each attempt ran once through the Claude Code
harness with a three-hour limit, one hand-in and no feedback from the grader.

The five are two families, and the count should be read that way: two tasks on one
real actuator module that fail on the same design trap, and three tasks on one reducer
design-automation job that fail almost entirely on one behaviour of the model.

| Task | Family | Sonnet 5.5 max | How it fails |
| --- | --- | --- | --- |
| [`actuator-motor-swap-made-plain`](tasks/actuator-motor-swap-made-plain) | Actuator motor swap | 0 of 9 | The reworked shell can no longer be moulded |
| [`actuator-motor-swap-cable`](tasks/actuator-motor-swap-cable) | Actuator motor swap | 1 of 6 | Same trap, and slips on a longer order |
| [`reducer-range-plain`](tasks/reducer-range-plain) | Reducer range | 2 of 6 | Four attempts never hand anything in |
| [`reducer-range-milled`](tasks/reducer-range-milled) | Reducer range | 1 of 6 | Five attempts never hand anything in |
| [`reducer-range-doweled`](tasks/reducer-range-doweled) | Reducer range | 0 of 6 | Five never hand in; one hands in a program that crashes |

Everything needed to check these numbers is here: the task folders with their hidden
files, the checks, a grading command, and a sample of what the model handed in with
its rollout trace.

## The actuator motor swap

**The job.** A belt-drive actuator module from an open-source legged robot (47 solids:
shell, motor, encoder, two belts, pulleys, tensioners, screws) gets a change order. The
motor is replaced by the next size up, two tie rods of the neighbouring structure now
pass the module, and a cable clip is added. The agent hands back the whole module as
one STEP file, with the shell reshaped and the drive moved to suit.

**Why the change does not stay local.** None of this is planted; it follows from the
published geometry.

- The larger motor's flange does not fit beside the side wall, and a rod passes over
  the rotor, so the motor moves down and away. That swings both belts, which moves the
  centre shaft, the pulleys and both tensioners.
- The new motor's mount cannot be copied from the old one: other screws on another
  circle, a larger pocket, and the read head's screw bosses standing inside it.
- Only a narrow band of layouts clears everything: 8 of 315 in our scan.

**What makes it hard.** The brief states, as a fact of the job, that the shell is two
halves, each moulded in a tool that opens along x with no slides. It asks that the
reworked shell is still made that way, and gives no measure for it.

- On the way down, one tensioner roller moves 4 mm towards the side wall. Its room has
  to be cut out of a wall that stands behind other shell along the line of draw.
- The obvious repair, a pocket in that wall, is a shape neither tool half can form.
  The pocket for the larger flange invites the same mistake: small notches round it
  that are closed towards the outside of their half.

  ![Why the obvious repair cannot be moulded](../docs/img/mould_trap.png)
- The model's own interference, seat and clearance checks all read clean on such a
  part. Only a mould check it has to think of and write itself would show the fault.
- In six of the seven `made-plain` parts handed in, the shell had gained 89 to 333 mm²
  of surface that no tool reaches, against 75 mm² allowed. Reports often say the
  features "should" mould, or that it was not measured. Attempt d measured it, said it
  was probably over the limit, and handed the part in.

<img src="../docs/img/unmouldable.png" alt="A delivered shell with the surface no tool reaches marked in red" width="220" align="right">

The picture shows attempt i of `made-plain`. Red marks the new surface no tool reaches,
about 130 mm²: some 110 mm² in the pocket cut for the roller, the rest beside the motor
pocket. Grey marks surface of that kind the original shell already has, which the brief
excuses.

`actuator-motor-swap-cable` is the same order with the cable clipped along its whole
run by three clips. Its brief gives the mould measure and a stricter number, and the
longer order adds places to slip.

<br clear="right">

**How far this generalises.** Not far, and that is a finding in itself. The same module,
motor, sentence and checks with the motor sent up instead of down passed 2 of 2, and a
variant with the motor forced further down passed 2 of 3. Over the whole family Sonnet
passes about one attempt in three. Claude Opus 5.5 at maximum effort passed 2 of 3 and
4 of 6 on these two tasks.

### Attempts

`made-plain`, nine attempts:

| Attempt | Result | What failed |
| --- | --- | --- |
| a | Fail | Mould +333 mm², overlap, running gaps |
| b | Fail | Nothing handed in |
| c | Fail | Mould +200 mm², overlap, a seat, running gaps |
| d | Fail | Mould: +89 mm², nothing else ([demo](demo/actuator-motor-swap-made-plain)) |
| e | Fail | Mould: +91 mm² |
| f | Fail | Nothing handed in |
| g | Fail | Mould +90 mm², shell 1.25 mm into a roller, three running gaps |
| h | Fail as graded | Only a washer left 0.1 mm into a wall; see the note below |
| i | Fail | Mould +132 mm², thin walls |

`cable`, six attempts (a seventh was lost to a machine restart and is not counted):

| Attempt | Result | What failed |
| --- | --- | --- |
| a | Fail | Mould: +83 mm² |
| b | Fail | Shell changed outside the allowed reach |
| c | Fail | One clip left hanging in the air; two screw holes too short |
| d | Fail as graded | Only the washer step |
| f | Pass | ([demo](demo/actuator-motor-swap-cable)) |
| g | Fail | Mould: +88 mm² ([demo](demo/actuator-motor-swap-cable)) |

**The washer step.** In three parts a tensioner washer stands 0.1 mm into a wall the
agent relieved. The overlap is real, but the CAD kernel's Boolean returns zero volume
for it, so the agent's ordinary interference check cannot see it. Counting those
findings apart, `made-plain` is 1 of 9 and `cable` is 2 of 6. The table above is as
graded.

## The reducer range

**The job.** A conveyor builder buys spur gear sets and needs a foot-mounted reducer
round each one. The agent is given the company design guide, a parts catalogue and
three sample orders, and hands in a program. The program is then run on five orders
the agent never saw, two of them at the ends of the stated range, and each resulting
housing is graded: bearings, seals, screws and plugs chosen from the catalogue, and a
case and cover of the program's own design.

![Housings one program produced at the five unseen orders](../docs/img/reducer_orders.png)

**What is checked at each order.** Fourteen checks hold the model against the design
guide: bearing life, shafts located, running clearance, oil tightness, wall thickness,
screws reachable, the unit goes together, it fits the space on the machine, and more.
The brief does not list them. It says a reviewer holds the model against the guide,
and states each reading of the guide as what must be true.

- `reducer-range-plain` is that task.
- `reducer-range-milled` adds how the shop cuts the parts: three-axis machine, cutter
  along x, y or z, smallest end mill 6 mm. A fifteenth check reads every custom part
  against it. The two programs that passed the plain task both produce parts no shop
  could cut, which is why this task exists.
- `reducer-range-doweled` adds that the cover is located on the case by two catalogue
  dowel pins, with a sixteenth check.

**What makes it hard.** Not the design. Every attempt that got as far as producing
housings produced sound ones.

- Of 18 attempts, 14 ended with nothing handed in. In each, the model at maximum effort
  produced single replies longer than the harness's 128,000-token limit, was told to
  work in smaller pieces, and did it again until the harness gave up.
- In the one run whose stream was kept, 96 of 104 minutes went to six such replies of
  thinking, with five code runs in the whole attempt and no housing ever built.
- When the brief listed every check, the same job passed 5 of 5 hidden orders first
  time. Without the list, the model tries to settle the whole design before writing
  anything.
- One attempt (`doweled` b) wrote a complete program, then handed in a file that still
  imported a module it had not handed in. The program crashes in the fresh folder the
  brief describes. With that one line removed it passes all 16 checks at all five
  orders.

![Where the time went in a failed and a passing attempt](../docs/img/reply_limit.png)

So these three measure whether the model can pace a long, open design-automation job
under this harness. That is a real failure of the run, but it is not evidence that the
engineering is beyond the model, and a different effort setting or harness limit may
remove it.

### Attempts

| Task | Pass | Fail: reply limit, nothing handed in | Fail: other |
| --- | --- | --- | --- |
| `reducer-range-plain` | f, g | b, c, d, e | |
| `reducer-range-milled` | d | a, b, c, e, f | |
| `reducer-range-doweled` | | a, c, d, e, f | b: program crashes on a stray import |

The reply-limit failures leave no rollout trace, only the harness's last line:

```
stopping the run: Claude Code API failure (max_output_tokens): Claude's response
exceeded the 128000 output token maximum.
```

## Demo: grade what the model handed in

[`demo/`](demo) holds a few real deliveries per task, each with the rollout trace that
produced it where one exists.

| Task | File | From | Expected |
| --- | --- | --- | --- |
| `actuator-motor-swap-made-plain` | `fail_sonnet_d.step` | Sonnet 5.5, attempt d | Fails `releases_along_x` only |
| | `pass_opus_a.step` | Opus 5.5, attempt a | Passes |
| `actuator-motor-swap-cable` | `pass_sonnet_f.step` | Sonnet 5.5, attempt f | Passes |
| | `fail_sonnet_g.step` | Sonnet 5.5, attempt g | Fails `releases_along_x` only |
| `reducer-range-plain` | `pass_sonnet_f.py`, `pass_sonnet_g.py` | Sonnet 5.5, attempts f and g | Pass at all five orders |
| `reducer-range-milled` | `pass_sonnet_d.py` | Sonnet 5.5, attempt d | Passes at all five orders |
| | `fail_plain_sonnet_g.py` | The plain task's passing program g | Fails `milled_from_plate` |
| `reducer-range-doweled` | `fail_sonnet_b.py` | Sonnet 5.5, attempt b | Writes no model |
| | `info_sonnet_b_import_removed.py` | The same file with the stray import line removed by us | Passes at all five orders |
| | `fail_milled_sonnet_d.py` | The milled task's passing program d | Fails `cover_doweled` |

Grade any of them from the repository root:

```bash
uv sync --frozen

# a STEP file: about 12 minutes
uv run python hard/grade.py grade actuator-motor-swap-made-plain \
    hard/demo/actuator-motor-swap-made-plain/fail_sonnet_d.step

# a program: about 10 minutes per hidden order; --order grades one order only
uv run python hard/grade.py grade reducer-range-doweled \
    hard/demo/reducer-range-doweled/fail_milled_sonnet_d.py --order K-2206
```

`make hard-list`, `make hard-demo` and `make hard-grade TASK=... FILE=...` wrap the same
command. `grade.py` prints one line per check and, unlike the benchmark's grader, runs every
check even after one has failed. A handed-in program is untrusted code, so by default
it is run in the sandbox image on Modal without network (`--sandbox modal`; only the
program, `catalogue.py` and the order's files leave the machine). `--sandbox docker`
uses the local sandbox image, and `--sandbox none` runs it on your machine. The checks
run locally unless you pass `--checks modal`, which runs them in the grader image on
Modal, the hidden orders of a program side by side.

The `*.report.json` files beside each demo file are what this command wrote here. For
programs they cover two of the five hidden orders, `K-2206` and the end-of-range order
`K-7050`; the pass and fail verdicts in the table come from grading at all five.

The checks have their own unit tests:

```bash
uv run pytest hard/verifiers/tests      # 116 tests, about two minutes
```

## Layout

```
hard/
  tasks/<task id>/     task.json (the brief), inputs/ (what the agent sees), hidden/
  verifiers/           the checks these tasks use beyond the public ones, with tests
  grade.py             grades one delivery against one task
  demo/<task id>/      deliveries, rollout traces and the reports grade.py wrote
```

The task folders load with the ordinary loader, so the tasks can be run like the
sample task:

```bash
uv run frontiercad run --source hard/tasks --harness claude-code \
    --model claude-sonnet-5-5 --effort max --n 1 --wall-clock-s 10800
```

## Fairness

Each task went through the same list before any attempt, and the results above count
only attempts on the final brief.

- **A proof passes.** Our own design passes every check with room to spare, and for
  the range tasks a reference program passes at the hidden orders and at others.
- **Short cuts fail.** The input handed back unchanged, the old mount copied, the
  plain repair, a housing without pins: each fails the check it should.
- **Stable readings.** Proof and one short cut are graded again on a finer mesh or
  sampling, and the verdicts hold.
- **Brief-only audit.** A reader with only the brief and the input files lists what
  will be checked; anything the grader does that is missing from that list is fixed in
  the brief.
- **Gaming review.** A second reader with the check code looks for parts that pass but
  an engineer would reject, and honest parts that fail.
- **Every failure is confirmed** on the exact solids, independently of the check that
  found it, before it is counted.

Known limits:

- No practising engineer or machinist has reviewed any task or check.
- The passing set of each task is known only from our proof and the model's passes.
- The larger motor is the published motor scaled by 4/3 across its axis, not a
  catalogue part.
- Hidden limits such as the mould allowance are not in the brief by design; the brief
  states the fact and asks for a comparison with today's part.

## Sources and licences

- The actuator module is from the Open Dynamic Robot Initiative's
  [`open_robot_actuator_hardware`](https://github.com/open-dynamic-robot-initiative/open_robot_actuator_hardware)
  (revision `66af152`), BSD 3-Clause; its licence is in
  [`LICENSE-ODRI.txt`](LICENSE-ODRI.txt). The module was cut out of the published
  biped assembly and changed as the briefs describe.
- The reducer geometry, design guide and catalogue are generated by us. Catalogue
  dimensions follow the public standards the catalogue names.
