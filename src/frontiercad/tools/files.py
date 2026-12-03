"""list_files, read_file and view_image: access to the task inputs."""

from __future__ import annotations

from pydantic import BaseModel, Field, PrivateAttr

from frontiercad.tools.base import PngImage, Tool, ToolError, ToolInput, ToolOutput

DEFAULT_READ_BYTES = 20_000
MAX_READ_BYTES = 200_000
MAX_IMAGE_BYTES = 5_000_000
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class ListFilesInput(ToolInput):
    pass


class FileEntry(BaseModel):
    path: str
    size_bytes: int


class ListFilesOutput(ToolOutput):
    files: tuple[FileEntry, ...]


class ListFiles(Tool[ListFilesInput, ListFilesOutput]):
    """Lists every file in the workspace."""

    @property
    def name(self) -> str:
        return "list_files"

    @property
    def description(self) -> str:
        return "List every file under /workspace (task inputs and your outputs) with its size."

    @property
    def input_model(self) -> type[ListFilesInput]:
        return ListFilesInput

    def run(self, args: ListFilesInput) -> ListFilesOutput:
        root = self.context.workspace
        entries = sorted(
            (p.relative_to(root).as_posix(), p.stat().st_size)
            for p in root.rglob("*")
            if p.is_file() and not p.is_symlink()
        )
        return ListFilesOutput(files=tuple(FileEntry(path=p, size_bytes=s) for p, s in entries))


class ReadFileInput(ToolInput):
    path: str = Field(min_length=1, description="Path relative to /workspace.")
    offset: int = Field(default=0, ge=0, description="Byte offset to start reading from.")
    max_bytes: int = Field(default=DEFAULT_READ_BYTES, gt=0, le=MAX_READ_BYTES)


class ReadFileOutput(ToolOutput):
    path: str
    size_bytes: int
    offset: int
    content: str
    truncated: bool = Field(description="True if the file continues past the returned content.")


class ReadFile(Tool[ReadFileInput, ReadFileOutput]):
    """Reads a slice of a workspace file as text."""

    @property
    def name(self) -> str:
        return "read_file"

    @property
    def description(self) -> str:
        return (
            "Read a file under /workspace as text (STEP files are text). Returns up to "
            "max_bytes starting at offset; `truncated` says whether more remains."
        )

    @property
    def input_model(self) -> type[ReadFileInput]:
        return ReadFileInput

    def run(self, args: ReadFileInput) -> ReadFileOutput:
        path = self.context.resolve_in_workspace(args.path)
        if not path.is_file():
            raise ToolError(f"no such file: {args.path!r}")
        size = path.stat().st_size
        with path.open("rb") as handle:
            handle.seek(args.offset)
            data = handle.read(args.max_bytes)
        return ReadFileOutput(
            path=args.path,
            size_bytes=size,
            offset=args.offset,
            content=data.decode("utf-8", errors="replace"),
            truncated=args.offset + len(data) < size,
        )


class ViewImageInput(ToolInput):
    path: str = Field(min_length=1, description="Path of a PNG file, relative to /workspace.")


class ViewImageOutput(ToolOutput):
    path: str
    size_bytes: int
    _images: tuple[PngImage, ...] = PrivateAttr(default=())

    def images(self) -> tuple[PngImage, ...]:
        return self._images


class ViewImage(Tool[ViewImageInput, ViewImageOutput]):
    """Shows a PNG file of the workspace, such as a drawing among the task inputs."""

    @property
    def name(self) -> str:
        return "view_image"

    @property
    def description(self) -> str:
        return "Look at a PNG image under /workspace, for example a drawing given with the task."

    @property
    def input_model(self) -> type[ViewImageInput]:
        return ViewImageInput

    def run(self, args: ViewImageInput) -> ViewImageOutput:
        path = self.context.resolve_in_workspace(args.path)
        if not path.is_file():
            raise ToolError(f"no such file: {args.path!r}")
        size = path.stat().st_size
        if size > MAX_IMAGE_BYTES:
            raise ToolError(f"{args.path!r} is larger than {MAX_IMAGE_BYTES} bytes")
        data = path.read_bytes()
        if not data.startswith(PNG_SIGNATURE):
            raise ToolError(f"{args.path!r} is not a PNG image")
        output = ViewImageOutput(path=args.path, size_bytes=size)
        output._images = (PngImage(label=args.path, data=data),)
        return output
