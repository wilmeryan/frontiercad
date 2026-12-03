from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Generator
from pathlib import Path

import cadquery as cq
import pytest
from fastmcp import Client
from mcp.types import ImageContent, TextContent
from pydantic import ValidationError

from frontiercad.geometry import SolidModel
from frontiercad.tools import (
    ALL_TOOL_NAMES,
    PngImage,
    Tool,
    ToolContext,
    ToolError,
    ToolInput,
    ToolOutput,
    ToolRegistry,
    build_registry,
)
from frontiercad.tools.base import HandleStore
from frontiercad.tools.client import ToolClient, ToolRequest
from frontiercad.tools.export_step import ExportStep, ExportStepInput
from frontiercad.tools.files import ListFiles, ListFilesInput, ReadFile, ReadFileInput
from frontiercad.tools.interference import CheckInterference, CheckInterferenceInput
from frontiercad.tools.measure import Measure, MeasureInput
from frontiercad.tools.render import Render, RenderInput, RenderOutput, View, render_png
from frontiercad.tools.run_code import RunCode, RunCodeInput, RunCodeOutput
from frontiercad.tools.server import McpToolBinding, allowlist_from_env, build_server

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
BOX_CODE = "import cadquery as cq\nresult = cq.Workplane('XY').box(10, 20, 30)\nprint('built')"


@pytest.fixture
def context(tmp_path: Path) -> ToolContext:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return ToolContext(workspace=workspace, handle_dir=tmp_path / "handles")


@pytest.fixture
def handle(context: ToolContext) -> str:
    output = RunCode(context).run(RunCodeInput(code=BOX_CODE))
    assert output.handle is not None
    return output.handle


class TestToolContext:
    def test_paths(self, context: ToolContext) -> None:
        assert context.output_dir == context.workspace / "out"
        assert isinstance(context.handles, HandleStore)
        assert context.resolve_in_workspace("a/b.step") == context.workspace.resolve() / "a/b.step"

    @pytest.mark.parametrize("path", ["../outside", "/etc/passwd", "a/../../b"])
    def test_paths_cannot_escape_the_workspace(self, context: ToolContext, path: str) -> None:
        with pytest.raises(ToolError, match="outside the workspace"):
            context.resolve_in_workspace(path)


class TestHandleStore:
    def test_unknown_and_invalid_handles(self, context: ToolContext) -> None:
        with pytest.raises(ToolError, match="unknown handle"):
            context.handles.load("s-000000000000")
        with pytest.raises(ToolError, match="invalid handle"):
            context.handles.load("../../etc/passwd")

    def test_loads_a_stored_solid(self, context: ToolContext, handle: str) -> None:
        assert context.handles.load(handle).volume == pytest.approx(6000.0)


class TestRunCode:
    def test_returns_output_and_a_handle(self, context: ToolContext) -> None:
        output = RunCode(context).run(RunCodeInput(code=BOX_CODE))
        assert isinstance(output, RunCodeOutput)
        assert output.ok
        assert output.stdout == "built\n"
        assert output.handle is not None
        assert output.error is None

    def test_same_code_gives_the_same_handle(self, context: ToolContext) -> None:
        first = RunCode(context).run(RunCodeInput(code=BOX_CODE))
        second = RunCode(context).run(RunCodeInput(code=BOX_CODE))
        assert first.handle == second.handle

    def test_runs_in_the_workspace(self, context: ToolContext) -> None:
        (context.workspace / "note.txt").write_text("hello")
        code = "print(open('note.txt').read())\n" + BOX_CODE
        assert RunCode(context).run(RunCodeInput(code=code)).stdout.startswith("hello")

    def test_exception_is_reported_with_traceback(self, context: ToolContext) -> None:
        output = RunCode(context).run(
            RunCodeInput(code="print('before')\nraise ValueError('boom')")
        )
        assert not output.ok
        assert output.handle is None
        assert output.stdout == "before\n"
        assert "ValueError: boom" in output.stderr
        assert output.error is not None

    def test_missing_result_is_an_error(self, context: ToolContext) -> None:
        output = RunCode(context).run(RunCodeInput(code="x = 1"))
        assert not output.ok
        assert "did not assign a variable named `result`" in output.stderr

    def test_result_must_be_a_solid(self, context: ToolContext) -> None:
        wire = "import cadquery as cq\nresult = cq.Workplane('XY').rect(1, 2)"
        assert "no solid" in RunCode(context).run(RunCodeInput(code=wire)).stderr
        assert "not usable" in RunCode(context).run(RunCodeInput(code="result = 42")).stderr

    def test_wall_clock_limit(self, tmp_path: Path) -> None:
        context = ToolContext(tmp_path, tmp_path / "handles", code_timeout_s=1.5)
        started = time.monotonic()
        output = RunCode(context).run(RunCodeInput(code="while True:\n    pass"))
        assert time.monotonic() - started < 10
        assert output.timed_out
        assert not output.ok
        assert output.error == "timed out after 1.5 s"

    def test_child_processes_are_killed_with_the_code(self, tmp_path: Path) -> None:
        context = ToolContext(tmp_path, tmp_path / "handles", code_timeout_s=1.5)
        code = "import subprocess\nsubprocess.run(['sleep', '300'])"
        started = time.monotonic()
        assert RunCode(context).run(RunCodeInput(code=code)).timed_out
        assert time.monotonic() - started < 10

    def test_memory_cap(self, tmp_path: Path) -> None:
        context = ToolContext(tmp_path, tmp_path / "handles", code_memory_bytes=300 * 1024**2)
        code = "import time\nblock = bytearray(900 * 1024 * 1024)\ntime.sleep(20)"
        output = RunCode(context).run(RunCodeInput(code=code))
        assert output.memory_exceeded
        assert not output.ok
        assert output.error == "memory cap of 300 MiB exceeded"

    def test_environment_of_the_code_holds_no_secrets(
        self, context: ToolContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-secret-value")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api-secret-value")
        code = "import os, json\nprint(json.dumps(dict(os.environ)))\n" + BOX_CODE
        output = RunCode(context).run(RunCodeInput(code=code))
        assert "secret-value" not in output.stdout
        seen = json.loads(output.stdout.splitlines()[0])
        assert "CLAUDE_CODE_OAUTH_TOKEN" not in seen
        assert "ANTHROPIC_API_KEY" not in seen

    def test_long_output_is_truncated(self, context: ToolContext) -> None:
        output = RunCode(context).run(RunCodeInput(code="print('x' * 100000)\n" + BOX_CODE))
        assert len(output.stdout) < 21000
        assert "truncated" in output.stdout

    def test_empty_code_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            RunCodeInput(code="")


class TestMeasure:
    def test_measurements(self, context: ToolContext, handle: str) -> None:
        output = Measure(context).run(MeasureInput(handle=handle))
        assert output.volume_mm3 == pytest.approx(6000.0)
        assert output.surface_area_mm2 == pytest.approx(2200.0)
        assert output.bounding_box_min == pytest.approx((-5, -10, -15))
        assert output.bounding_box_size == pytest.approx((10, 20, 30))
        assert output.centre_of_mass == pytest.approx((0, 0, 0), abs=1e-9)
        assert output.solid_count == 1
        assert output.is_valid
        assert output.face_counts["plane"] == 6
        assert output.face_counts["cylinder"] == 0


class TestRender:
    def test_default_views(self, context: ToolContext, handle: str) -> None:
        output = Render(context).run(RenderInput(handle=handle))
        assert isinstance(output, RenderOutput)
        assert output.views == (View.FRONT, View.TOP, View.RIGHT, View.ISO)
        images = output.images()
        assert [image.label for image in images] == ["front", "top", "right", "iso"]
        assert all(
            isinstance(image, PngImage) and image.data.startswith(PNG_MAGIC) for image in images
        )

    def test_images_are_not_part_of_the_json_output(
        self, context: ToolContext, handle: str
    ) -> None:
        output = Render(context).run(RenderInput(handle=handle, views=(View.ISO,)))
        assert json.loads(output.model_dump_json()) == {
            "views": ["iso"],
            "width_px": 512,
            "height_px": 512,
        }

    @pytest.mark.parametrize("view", list(View))
    def test_every_view_renders_deterministically(
        self, context: ToolContext, handle: str, view: View
    ) -> None:
        model = context.handles.load(handle)
        first = render_png(model, view, size_px=128)
        assert first.startswith(PNG_MAGIC)
        assert first == render_png(model, view, size_px=128)

    def test_views_differ(self, context: ToolContext, handle: str) -> None:
        model = context.handles.load(handle)
        assert render_png(model, View.FRONT, 128) != render_png(model, View.TOP, 128)

    def test_a_step_between_parallel_faces_is_outlined(self) -> None:
        """A raised pad on a plate has the plate's own orientation; seen from above
        only the height step can show where it is."""
        import io

        import cadquery as cq
        import numpy as np
        from PIL import Image

        def dark_pixels_inside(part: cq.Workplane) -> int:
            png = render_png(SolidModel.from_cadquery(part), View.TOP, 128)
            grey = np.asarray(Image.open(io.BytesIO(png)).convert("L"))
            return int((grey[30:100, 30:100] < 60).sum())

        plate = cq.Workplane("XY").box(40, 40, 2, centered=(True, True, False))
        pad = cq.Workplane("XY").workplane(offset=2).rect(10, 10).extrude(5)
        assert dark_pixels_inside(plate) == 0
        assert dark_pixels_inside(plate.union(pad)) > 20

    def test_invalid_view_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            RenderInput.model_validate({"handle": "s-1", "views": ["sideways"]})


class TestCheckInterference:
    def test_reports_overlap_per_file(self, context: ToolContext, handle: str) -> None:
        import cadquery as cq

        SolidModel.from_cadquery(cq.Workplane("XY").box(10, 10, 10)).to_step(
            context.workspace / "inside.step"
        )
        SolidModel.from_cadquery(cq.Workplane("XY").box(5, 5, 5).translate((100, 0, 0))).to_step(
            context.workspace / "far.step"
        )
        output = CheckInterference(context).run(
            CheckInterferenceInput(handle=handle, other_paths=("inside.step", "far.step"))
        )
        assert output.any_interference
        assert [(e.path, e.interferes) for e in output.results] == [
            ("inside.step", True),
            ("far.step", False),
        ]
        assert output.results[0].common_volume_mm3 == pytest.approx(1000.0)

    def test_bad_paths_are_tool_errors(self, context: ToolContext, handle: str) -> None:
        tool = CheckInterference(context)
        with pytest.raises(ToolError, match="not found"):
            tool.run(CheckInterferenceInput(handle=handle, other_paths=("missing.step",)))
        with pytest.raises(ToolError, match="outside the workspace"):
            tool.run(CheckInterferenceInput(handle=handle, other_paths=("../x.step",)))


class TestExportStep:
    def test_writes_the_deliverable(self, context: ToolContext, handle: str) -> None:
        output = ExportStep(context).run(ExportStepInput(handle=handle, filename="result.step"))
        assert output.path == "out/result.step"
        written = context.workspace / "out" / "result.step"
        assert written.stat().st_size == output.size_bytes
        assert SolidModel.from_step(written).volume == pytest.approx(6000.0)

    @pytest.mark.parametrize("filename", ["../result.step", "a/b.step", "result.txt", ".step"])
    def test_filename_must_be_a_plain_step_name(self, filename: str) -> None:
        with pytest.raises(ValidationError):
            ExportStepInput(handle="s-1", filename=filename)


class TestFiles:
    def test_list_files(self, context: ToolContext) -> None:
        (context.workspace / "b.step").write_text("bb")
        (context.workspace / "out").mkdir()
        (context.workspace / "out" / "a.step").write_text("a")
        output = ListFiles(context).run(ListFilesInput())
        assert [(f.path, f.size_bytes) for f in output.files] == [("b.step", 2), ("out/a.step", 1)]

    def test_read_file_in_slices(self, context: ToolContext) -> None:
        (context.workspace / "part.step").write_text("0123456789")
        tool = ReadFile(context)
        first = tool.run(ReadFileInput(path="part.step", max_bytes=4))
        assert (first.content, first.truncated, first.size_bytes) == ("0123", True, 10)
        rest = tool.run(ReadFileInput(path="part.step", offset=4))
        assert (rest.content, rest.truncated) == ("456789", False)

    def test_view_image_returns_a_png_and_rejects_other_files(self, context: ToolContext) -> None:
        png = render_png(SolidModel.from_cadquery(cq.Workplane("XY").box(10, 10, 10)), View.ISO, 64)
        (context.workspace / "drawing.png").write_bytes(png)
        (context.workspace / "notes.txt").write_text("not an image")
        tool = build_registry(context).get("view_image")
        output = tool.run(tool.input_model(path="drawing.png"))
        assert [(image.label, image.data) for image in output.images()] == [("drawing.png", png)]
        with pytest.raises(ToolError, match="not a PNG"):
            tool.run(tool.input_model(path="notes.txt"))
        with pytest.raises(ToolError, match="no such file"):
            tool.run(tool.input_model(path="missing.png"))

    def test_submit_hands_in_once_and_then_every_tool_refuses(
        self, context: ToolContext, handle: str
    ) -> None:
        registry = build_registry(context)
        output = registry.get("submit").invoke({"handle": handle})
        assert output.path == "out/result.step"
        assert (context.workspace / "out" / "result.step").stat().st_size == output.size_bytes
        for name, arguments in (
            ("submit", {"handle": handle}),
            ("measure", {"handle": handle}),
            ("run_code", {"code": "print(1)"}),
            ("list_files", {}),
        ):
            with pytest.raises(ToolError, match="the task has ended"):
                registry.get(name).invoke(arguments)

    def test_submit_program_hands_in_one_python_file_once(self, context: ToolContext) -> None:
        registry = build_registry(context)
        (context.workspace / "build.py").write_text("print('built')\n")
        (context.workspace / "notes.txt").write_text("not a program")
        for path, message in (
            ("missing.py", "no such file"),
            ("notes.txt", "one .py file"),
            ("../build.py", "outside the workspace"),
        ):
            with pytest.raises(ToolError, match=message):
                registry.get("submit_program").invoke({"path": path})
        output = registry.get("submit_program").invoke({"path": "build.py"})
        assert output.path == "out/program.py"
        assert (context.workspace / "out" / "program.py").read_text() == "print('built')\n"
        with pytest.raises(ToolError, match="the task has ended"):
            registry.get("run_code").invoke({"code": "print(1)"})

    def test_tools_work_until_something_is_submitted(
        self, context: ToolContext, handle: str
    ) -> None:
        registry = build_registry(context)
        registry.get("export_step").invoke({"handle": handle, "filename": "result.step"})
        assert registry.get("measure").invoke({"handle": handle}).solid_count == 1

    def test_read_file_errors(self, context: ToolContext) -> None:
        with pytest.raises(ToolError, match="no such file"):
            ReadFile(context).run(ReadFileInput(path="missing.step"))
        with pytest.raises(ToolError, match="outside the workspace"):
            ReadFile(context).run(ReadFileInput(path="../../etc/passwd"))


class TestToolBaseAndRegistry:
    def test_every_tool_is_a_typed_tool(self, context: ToolContext) -> None:
        registry = build_registry(context)
        assert registry.names() == ALL_TOOL_NAMES
        for tool in registry.tools():
            assert isinstance(tool, Tool)
            assert issubclass(tool.input_model, ToolInput)
            assert tool.description
            assert tool.input_schema()["type"] == "object"
            assert tool.context is context

    def test_invoke_validates_arguments(self, context: ToolContext, handle: str) -> None:
        tool = build_registry(context).get("measure")
        assert isinstance(tool.invoke({"handle": handle}), ToolOutput)
        with pytest.raises(ValidationError):
            tool.invoke({"handle": handle, "extra": 1})
        with pytest.raises(ValidationError):
            tool.invoke({})

    def test_tool_output_has_no_images_by_default(self) -> None:
        assert ToolOutput().images() == ()

    def test_allowlist_restricts_the_registry(self, context: ToolContext) -> None:
        registry = build_registry(context, ["measure", "run_code"])
        assert registry.names() == ("run_code", "measure")
        with pytest.raises(KeyError):
            registry.get("render")
        with pytest.raises(ValueError, match="unknown tools"):
            build_registry(context, ["run_code", "shell"])

    def test_registry_rejects_duplicates(self, context: ToolContext) -> None:
        registry = ToolRegistry([Measure(context)])
        with pytest.raises(ValueError, match="already registered"):
            registry.register(Measure(context))


class TestMcpServer:
    def test_allowlist_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("FRONTIERCAD_TOOLS", raising=False)
        assert allowlist_from_env() is None
        monkeypatch.setenv("FRONTIERCAD_TOOLS", "run_code, measure,")
        assert allowlist_from_env() == ["run_code", "measure"]

    def test_binding_exposes_name_description_and_schema(self, context: ToolContext) -> None:
        binding = McpToolBinding(Measure(context))
        assert binding.name == "measure"
        assert binding.parameters["required"] == ["handle"]

    def test_server_round_trip_in_memory(self, context: ToolContext) -> None:
        server = build_server(build_registry(context, ["run_code", "render", "measure"]))

        async def scenario() -> None:
            async with Client(server) as client:
                assert [t.name for t in await client.list_tools()] == [
                    "run_code",
                    "render",
                    "measure",
                ]
                ran = await client.call_tool_mcp("run_code", {"code": BOX_CODE})
                assert not ran.is_error
                first = ran.content[0]
                assert isinstance(first, TextContent)
                handle = json.loads(first.text)["handle"]

                rendered = await client.call_tool_mcp(
                    "render", {"handle": handle, "views": ["iso"]}
                )
                kinds = [type(block) for block in rendered.content]
                assert kinds == [TextContent, ImageContent]

                unknown = await client.call_tool_mcp("measure", {"handle": "s-nope"})
                assert unknown.is_error
                invalid = await client.call_tool_mcp("measure", {"wrong": 1})
                assert invalid.is_error

        asyncio.run(scenario())


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port


@pytest.fixture
def server_url(tmp_path: Path) -> Generator[str]:
    """A real tool server process on a loopback port."""
    port = _free_port()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "frontiercad.tools.server",
            "--workspace",
            str(workspace),
            "--handle-dir",
            str(tmp_path / "handles"),
            "--port",
            str(port),
        ],
        env=os.environ | {"FRONTIERCAD_TOOLS": "run_code,measure,render"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}/mcp"
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                ToolClient(url).ping()
                break
            except Exception:
                if time.monotonic() > deadline or process.poll() is not None:
                    raise
                time.sleep(0.2)
        yield url
    finally:
        process.terminate()
        process.wait(timeout=10)


class TestToolClient:
    def test_request_model(self) -> None:
        request = ToolRequest.model_validate_json(
            '{"name": "measure", "arguments": {"handle": "h"}}'
        )
        assert request.arguments == {"handle": "h"}

    def test_list_and_call_over_http(self, server_url: str) -> None:
        client = ToolClient(server_url)
        assert client.ping() == {"ok": True, "tools": 3}
        listing = client.list_tools()["tools"]
        assert isinstance(listing, list)
        names = [tool["name"] for tool in listing if isinstance(tool, dict)]
        assert names == ["run_code", "render", "measure"]

        ran = client.call(ToolRequest(name="run_code", arguments={"code": BOX_CODE}))
        assert ran["is_error"] is False
        content = ran["content"]
        assert isinstance(content, list)
        block = content[0]
        assert isinstance(block, dict)
        text = block["text"]
        assert isinstance(text, str)
        handle = json.loads(text)["handle"]

        rendered = client.call(
            ToolRequest(name="render", arguments={"handle": handle, "views": ["top"]})
        )
        blocks = rendered["content"]
        assert isinstance(blocks, list)
        assert [b["type"] for b in blocks if isinstance(b, dict)] == ["text", "image"]

        failed = client.call(ToolRequest(name="measure", arguments={"handle": "s-nope"}))
        assert failed["is_error"] is True
