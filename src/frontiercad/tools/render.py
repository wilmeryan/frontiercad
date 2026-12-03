"""render: PNG views of a solid."""

from __future__ import annotations

import io
from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import Field, PrivateAttr

from frontiercad.tools.base import PngImage, Tool, ToolInput, ToolOutput

if TYPE_CHECKING:
    from frontiercad.geometry import SolidModel

IMAGE_SIZE_PX = 512
# A depth jump between neighbouring pixels larger than this many pixels is drawn as an edge.
DEPTH_EDGE_PX = 3.0


class View(StrEnum):
    FRONT = "front"
    BACK = "back"
    LEFT = "left"
    RIGHT = "right"
    TOP = "top"
    BOTTOM = "bottom"
    ISO = "iso"


Axis = tuple[float, float, float]

_S2 = 2.0**-0.5
_S3 = 3.0**-0.5
_S6 = 6.0**-0.5

# Orthographic cameras for a Z-up model: (screen right, screen up, towards the viewer).
CAMERAS: dict[View, tuple[Axis, Axis, Axis]] = {
    View.FRONT: ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
    View.BACK: ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    View.RIGHT: ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
    View.LEFT: ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0)),
    View.TOP: ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    View.BOTTOM: ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
    View.ISO: ((_S2, _S2, 0.0), (-_S6, _S6, 2.0 * _S6), (_S3, -_S3, _S3)),
}

CAPTIONS: dict[View, str] = {
    View.FRONT: "front: X right, Z up",
    View.BACK: "back: -X right, Z up",
    View.RIGHT: "right: Y right, Z up",
    View.LEFT: "left: -Y right, Z up",
    View.TOP: "top: X right, Y up",
    View.BOTTOM: "bottom: X right, -Y up",
    View.ISO: "iso: seen from +X -Y +Z",
}

DEFAULT_VIEWS: tuple[View, ...] = (View.FRONT, View.TOP, View.RIGHT, View.ISO)


class RenderInput(ToolInput):
    handle: str = Field(description="Handle returned by run_code.")
    views: tuple[View, ...] = Field(
        default=DEFAULT_VIEWS,
        min_length=1,
        max_length=len(View),
        description="Views to render: front, back, left, right, top, bottom (orthographic), iso.",
    )


class RenderOutput(ToolOutput):
    views: tuple[View, ...]
    width_px: int = IMAGE_SIZE_PX
    height_px: int = IMAGE_SIZE_PX
    _images: tuple[PngImage, ...] = PrivateAttr(default=())

    def images(self) -> tuple[PngImage, ...]:
        return self._images

    def with_images(self, images: tuple[PngImage, ...]) -> RenderOutput:
        self._images = images
        return self


class Render(Tool[RenderInput, RenderOutput]):
    """Renders shaded orthographic and isometric views with a software z-buffer."""

    @property
    def name(self) -> str:
        return "render"

    @property
    def description(self) -> str:
        return (
            "Render shaded PNG images of a solid with an orthographic camera. Views: front "
            "(looking along +Y), back, left, right (looking along -X), top (looking along "
            "-Z), bottom, and iso. Z is up. "
            "One image is returned per requested view, in order."
        )

    @property
    def input_model(self) -> type[RenderInput]:
        return RenderInput

    def run(self, args: RenderInput) -> RenderOutput:
        model = self.context.handles.load(args.handle)
        images = tuple(
            PngImage(label=view.value, data=render_png(model, view)) for view in args.views
        )
        return RenderOutput(views=args.views).with_images(images)


def render_png(model: SolidModel, view: View, size_px: int = IMAGE_SIZE_PX) -> bytes:
    """Rasterise one view of ``model`` to PNG bytes with a z-buffer."""
    import numpy as np
    from PIL import Image, ImageDraw

    vertices, faces = model.triangles()
    points = np.asarray(vertices, dtype=np.float64)
    index = np.asarray(faces, dtype=np.int64)
    right, up, toward = (np.asarray(axis, dtype=np.float64) for axis in CAMERAS[view])

    # Project to screen space; a larger depth is closer to the viewer.
    screen_x, screen_y, depth = points @ right, points @ up, points @ toward
    margin = 0.08 * size_px
    span = max(float(np.ptp(screen_x)), float(np.ptp(screen_y)), 1e-9)
    scale = (size_px - 2.0 * margin) / span
    px = (screen_x - 0.5 * (screen_x.min() + screen_x.max())) * scale + 0.5 * size_px
    py = 0.5 * size_px - (screen_y - 0.5 * (screen_y.min() + screen_y.max())) * scale

    corners = points[index]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    light = -0.35 * right + 0.55 * up + 0.75 * toward
    light /= np.linalg.norm(light)

    z_buffer = np.full((size_px, size_px), -np.inf)
    shade = np.zeros((size_px, size_px))
    facing = np.zeros((size_px, size_px, 3))
    for triangle in range(index.shape[0]):
        if lengths[triangle] == 0.0:
            continue
        normal = normals[triangle] / lengths[triangle]
        if float(normal @ toward) <= 0.0:
            continue  # back face of a closed solid
        a, b, c = index[triangle]
        x0, x1, x2 = float(px[a]), float(px[b]), float(px[c])
        y0, y1, y2 = float(py[a]), float(py[b]), float(py[c])
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if area == 0.0:
            continue
        col_lo, col_hi = max(int(min(x0, x1, x2)), 0), min(int(max(x0, x1, x2)) + 1, size_px - 1)
        row_lo, row_hi = max(int(min(y0, y1, y2)), 0), min(int(max(y0, y1, y2)) + 1, size_px - 1)
        if col_lo > col_hi or row_lo > row_hi:
            continue
        cols, rows = np.meshgrid(
            np.arange(col_lo, col_hi + 1) + 0.5, np.arange(row_lo, row_hi + 1) + 0.5
        )
        w1 = ((cols - x0) * (y2 - y0) - (x2 - x0) * (rows - y0)) / area
        w2 = ((x1 - x0) * (rows - y0) - (cols - x0) * (y1 - y0)) / area
        w0 = 1.0 - w1 - w2
        z = w0 * depth[a] + w1 * depth[b] + w2 * depth[c]
        window = (slice(row_lo, row_hi + 1), slice(col_lo, col_hi + 1))
        visible = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9) & (z > z_buffer[window])
        z_buffer[window][visible] = z[visible]
        shade[window][visible] = 0.35 + 0.65 * max(float(normal @ light), 0.0)
        facing[window][visible] = normal

    covered = np.isfinite(z_buffer)
    # Outline pixels where the surface orientation, the coverage or the depth changes.
    # The depth test is what separates parallel faces at different heights, such as a
    # floor and the top of a wall seen from above. A surface seen at a slant changes
    # depth from pixel to pixel on its own, so that slope is allowed for first.
    edges = np.zeros((size_px, size_px), dtype=np.bool_)
    solid_depth = np.where(covered, z_buffer, 0.0)
    towards_viewer = np.maximum(facing @ toward, 1e-6)
    for axis, across in ((0, up), (1, right)):
        both = covered & np.roll(covered, -1, axis=axis)
        crease = np.sum(facing * np.roll(facing, -1, axis=axis), axis=2) < 0.9
        own_slope = np.abs(facing @ across) / towards_viewer
        jump = np.abs(solid_depth - np.roll(solid_depth, -1, axis=axis)) * scale
        step = jump > 2.0 * own_slope + DEPTH_EDGE_PX
        boundary = covered != np.roll(covered, -1, axis=axis)
        edges |= ((crease | step) & both) | boundary

    base = np.array([150.0, 180.0, 210.0])
    pixels = np.full((size_px, size_px, 3), 255.0)
    pixels[covered] = shade[covered][:, None] * base[None, :]
    pixels[edges] = 30.0
    image = Image.fromarray(pixels.clip(0.0, 255.0).astype(np.uint8), mode="RGB")
    ImageDraw.Draw(image).text((8, 6), CAPTIONS[view], fill=(0, 0, 0))

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
