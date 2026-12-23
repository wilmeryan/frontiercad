# The grader is the hard part

A task is only as good as its checks, and a check is geometry code that rests on
meshes, sample points, tolerances and a CAD kernel. Each of those failed at some point.
The cases below come from all the experiments, not only the five published tasks.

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

**What that changed.** Every task now goes through the same steps before any attempt,
and every failure is checked once more afterwards.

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

Back to the [README](../README.md).
