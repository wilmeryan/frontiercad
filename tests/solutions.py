"""CadQuery sources for the sample task: three deliberately wrong solutions.

Each assigns its solid to ``result``, like code passed to the run_code tool. The
reference solution lives with the task, in ``hidden/reference.py``.
"""

from __future__ import annotations

# A solid block filling the envelope: valid and in bounds, but about 0.207 kg.
SOLID_BLOCK = """
import cadquery as cq
result = cq.Workplane("XY").box(120.0, 80.0, 8.0, centered=(True, True, False))
"""

# Light enough and clear of the boss, but the bolt holes are 5 mm off in x.
MISALIGNED_HOLES = """
import cadquery as cq
result = (
    cq.Workplane("XY")
    .box(120.0, 80.0, 6.0, centered=(True, True, False))
    .faces(">Z").workplane()
    .pushPoints([(40.0, 25.0), (-40.0, 25.0), (-40.0, -25.0), (40.0, -25.0)])
    .hole(6.6)
    .faces(">Z").workplane().hole(32.0)
)
"""

# Correct holes and light enough, but the centre hole (20 mm) is smaller than the
# 30 mm boss of the mating part, so the plate cuts into it.
INTERFERING = """
import cadquery as cq
result = (
    cq.Workplane("XY")
    .box(120.0, 80.0, 6.0, centered=(True, True, False))
    .faces(">Z").workplane()
    .pushPoints([(45.0, 25.0), (-45.0, 25.0), (-45.0, -25.0), (45.0, -25.0)])
    .hole(6.6)
    .faces(">Z").workplane().hole(20.0)
)
"""
