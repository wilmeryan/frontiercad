"""Whether a part can be cut from a block on a three-axis mill.

The part is sampled on a grid of cubes, and the block it is cut from is taken to be
its bounding box. In one setup a flat-ended cutter comes in along
one direction: it removes a cell only if the cutter, standing over that cell, reaches it
with nothing of the part in its way. What is left over after the allowed number of
setups, and is not the part, could not have been cut: a sealed cavity, an undercut, a
slot narrower than the cutter. Slivers thinner than ``ignore_thinner_than_mm``, such as
the corner a round cutter leaves in a square pocket, are not counted.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from itertools import combinations
from pathlib import Path

import numpy as np
from frontiercad_hard.loads import material_cells
from frontiercad_hard.moulding import Mesh
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator
from scipy import ndimage

from frontiercad.geometry.model import SolidModel, Vec3
from frontiercad.verifiers.base import CheckResult, Verifier

AXIS_DIRECTIONS: tuple[Vec3, ...] = (
    (1.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, -1.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, 0.0, -1.0),
)

Cells = NDArray[np.bool_]
STAND_SLACK_CELLS, CLEAR_SLACK_CELLS = 0.75, 0.25


class MillingSetup(BaseModel):
    """The cutter, and the setups the shop allows.

    ``directions`` are the ways the cutter may point, from the spindle to its tip, each
    along a coordinate axis; one setup uses one of them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_diameter_mm: float = Field(gt=0.0)
    max_setups: int = Field(gt=0)
    directions: tuple[Vec3, ...] = Field(default=AXIS_DIRECTIONS, min_length=1)
    cell_mm: float = Field(default=0.5, gt=0.0)
    ignore_thinner_than_mm: float = Field(default=2.0, ge=0.0)
    max_uncut_mm3: float = Field(default=50.0, ge=0.0)
    # With this set, a sliver is forgiven only within this distance of where the cutter
    # reaches: the corner a round cutter leaves, not a slit or a small hole it cannot enter.
    sliver_reach_mm: float | None = Field(default=None, gt=0.0)
    # With this set, no more than ``max_thin_fraction`` of the surface may have less than
    # this much metal behind it. It also keeps out skins too thin for the grid to see.
    min_wall_mm: float | None = Field(default=None, gt=0.0)
    max_thin_fraction: float = Field(default=0.005, ge=0.0)
    # A STEP file in the hidden folder that the part is cut from, in place: a casting, or
    # a finished part that goes back on the mill. Without it the stock is the part's bounding box.
    stock: str | None = None

    @field_validator("directions")
    @classmethod
    def _along_an_axis(cls, directions: tuple[Vec3, ...]) -> tuple[Vec3, ...]:
        for direction in directions:
            if direction not in AXIS_DIRECTIONS:
                raise ValueError("a direction is a unit vector along a coordinate axis")
        return directions


class MillingAnalysis(BaseModel):
    """``uncut_mm3`` is the stock no setup could remove, with the best choice of
    ``setups``; ``uncut_one_setup_mm3`` lists it for each direction used alone."""

    model_config = ConfigDict(frozen=True)

    uncut_mm3: float
    setups: tuple[Vec3, ...]
    uncut_one_setup_mm3: dict[str, float]
    thin_fraction: float | None = None
    passed: bool


def analyse_milling(
    model: SolidModel, setup: MillingSetup, stock_model: SolidModel | None = None
) -> MillingAnalysis:
    size = setup.cell_mm
    margin = math.ceil(setup.tool_diameter_mm / size) + 1
    box = (stock_model or model).bounding_box
    origin = tuple(box.min[i] - margin * size for i in range(3))
    cells = tuple(math.ceil((box.max[i] - origin[i]) / size) + margin for i in range(3))
    part = material_cells(model, origin, cells, size)
    if stock_model is None:
        # The block the part is cut from is its bounding box; the margin round it is air.
        stock = np.zeros_like(part)
        stock[tuple(slice(margin, -margin) for _ in range(3))] = True
    else:
        stock = material_cells(stock_model, origin, cells, size)
    radius = setup.tool_diameter_mm / 2 / size
    thin = max(1, math.floor(setup.ignore_thinner_than_mm / size + 1e-9))

    def uncut(reached: Cells) -> float:
        left = stock & ~part & ~reached
        if thin > 1:
            thick = ndimage.binary_opening(left, structure=np.ones((thin,) * 3, dtype=bool))
            if setup.sliver_reach_mm is None:
                left = thick
            else:
                far = ndimage.distance_transform_edt(~reached) * size > setup.sliver_reach_mm
                left = thick | (left & far)
        return float(left.sum()) * size**3

    reach = {d: reached_from(part, d, radius) for d in setup.directions}
    alone = {",".join(f"{v:g}" for v in d): uncut(cells_) for d, cells_ in reach.items()}
    best: tuple[float, tuple[Vec3, ...]] | None = None
    for chosen in combinations(setup.directions, min(setup.max_setups, len(setup.directions))):
        reached = np.zeros_like(part)
        for direction in chosen:
            reached |= reach[direction]
        left = uncut(reached)
        if best is None or left < best[0]:
            best = (left, chosen)
    assert best is not None
    thin_share = None if setup.min_wall_mm is None else Mesh(model).thin_fraction(setup.min_wall_mm)
    return MillingAnalysis(
        uncut_mm3=best[0],
        setups=best[1],
        uncut_one_setup_mm3=alone,
        thin_fraction=thin_share,
        passed=best[0] <= setup.max_uncut_mm3
        and (thin_share is None or thin_share <= setup.max_thin_fraction),
    )


def reached_from(part: Cells, direction: Vec3, radius_cells: float) -> Cells:
    """The cells a flat-ended cutter pointing along ``direction`` can remove.

    Seen from where the cutter comes from, a cell is open until the part is met. Layer by
    layer across the cutter: its axis can stand wherever nothing is within its radius,
    and it clears everything within its radius of where it stands. Open cells get no
    deeper as the cutter goes in, so a place it can stand at one depth is one it could
    reach. Distances are between cell centres, so the cutter is given three quarters of
    a cell where it stands and a quarter where it clears: a hole of the cutter's own
    size is cut, a flat or slanted wall is cut clean, and what is left is real, such as
    the inside corner a round cutter cannot make sharp.
    """
    axis = int(np.argmax(np.abs(direction)))
    ordered = part if direction[axis] > 0 else np.flip(part, axis=axis)
    open_ = ~np.logical_or.accumulate(ordered, axis=axis)
    if direction[axis] < 0:
        open_ = np.flip(open_, axis=axis)
    layers = np.moveaxis(open_, axis, 0)
    out = np.zeros_like(layers)
    pad = math.ceil(radius_cells) + 2
    for index, layer in enumerate(layers):
        if layer.all():
            out[index] = True
            continue
        free = np.pad(layer, pad, constant_values=True)  # outside the grid is free air
        stands = ndimage.distance_transform_edt(free) > radius_cells - STAND_SLACK_CELLS
        if not stands.any():
            continue
        cleared = ndimage.distance_transform_edt(~stands) <= radius_cells + CLEAR_SLACK_CELLS
        out[index] = (cleared & free)[pad:-pad, pad:-pad]
    return np.moveaxis(out, 0, axis)


class Millable(Verifier):
    """Passes when a flat-ended cutter of ``tool_diameter_mm``, pointing along one of
    ``directions`` in each of at most ``max_setups`` setups, can remove all the stock
    round the part but ``max_uncut_mm3``. Sealed cavities, undercuts and slots narrower
    than the cutter fail. The parameters are a ``MillingSetup``."""

    @property
    def name(self) -> str:
        return "millable"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        setup = MillingSetup.model_validate(params)
        stock = None if setup.stock is None else SolidModel.from_step(hidden_dir / setup.stock)
        analysis = analyse_milling(self.load_candidate(candidate_step_path), setup, stock)
        return CheckResult(
            name=self.name,
            passed=analysis.passed,
            measured=analysis.model_dump(mode="json"),
            expected={"max_uncut_mm3": setup.max_uncut_mm3, "max_setups": setup.max_setups},
        )


VERIFIERS = [Millable()]
