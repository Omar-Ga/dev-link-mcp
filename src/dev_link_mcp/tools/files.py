"""Reading, writing, editing and organising files inside the workspace."""

from __future__ import annotations

import ast
import asyncio
import base64
import contextlib
import difflib
import errno
import io
import mimetypes
import os
import re
import shlex
import shutil
import stat
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, BinaryIO, TypeVar

import mcp.types as types
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from dev_link_mcp.runtime import Runtime
from dev_link_mcp.tools.base import ToolGroup
from dev_link_mcp.tools.common import DESTRUCTIVE, READ_ONLY, WRITE, clip
from dev_link_mcp.tools.diagnostics import check_file
from dev_link_mcp.tools.patches import (
    FileChange,
    apply_hunks,
    default_strip,
    detect_format,
    has_unnumbered_hunks,
    parse_openai_patch,
    parse_search_replace,
    parse_unnumbered_diff,
    unwrap,
)
from dev_link_mcp.workspace import read_at_most

_IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
# Lines longer than this are cut so one minified line cannot fill the whole response.
_MAX_LINE_CHARS = 2000
# Read size per readline call; keeps memory bounded on files with enormous lines.
_READ_CHUNK = 65536
_SNIFF_BYTES = 8192
_MAX_DIFF_CHARS = 20_000
_FULL_LINECOUNT_MAX_BYTES = 1_048_576
_IMAGE_COMPRESS_THRESHOLD = 500_000
_IMAGE_MAX_DIM = 1440
_RANGE_RE = re.compile(r"^(.+?):(\d+)(?:-(\d+))?$")
# Generated, vendored or cached trees that drown out the source in a tree listing.
_TREE_SKIP = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".gradle",
        ".next",
        ".nuxt",
        ".cache",
        ".idea",
        ".terraform",
        "dist",
        "build",
        "target",
        ".eggs",
        "coverage",
        ".coverage",
        "htmlcov",
    }
)


class EditSpec(BaseModel):
    old_string: Annotated[str, Field(description="Exact text to find, including whitespace and indentation.")]
    new_string: Annotated[str, Field(description="Replacement text.")]
    replace_all: Annotated[bool, Field(description="Replace every occurrence instead of requiring exactly one.")] = (
        False
    )


def _is_binary(sample: bytes) -> bool:
    """True when the sample has NUL bytes or is mostly not UTF-8."""
    if b"\0" in sample:
        return True
    try:
        sample.decode("utf-8")
    except UnicodeDecodeError:
        # Mostly-text files in a legacy encoding (or a sample cut mid-character) are still
        # readable with a few replacement characters; dense garbage is not.
        return sample.decode("utf-8", errors="replace").count("\ufffd") > len(sample) // 10
    return False


def _sniff(f: BinaryIO) -> bytes:
    """First bytes of an open file, leaving it positioned at the start."""
    sample = f.read(_SNIFF_BYTES)
    f.seek(0)
    return sample


def _human(size: int) -> str:
    value = float(size)
    for unit in ("B", "K", "M", "G"):
        if value < 1024 or unit == "G":
            return f"{int(value)}{unit}" if unit == "B" else f"{value:.1f}{unit}"
        value /= 1024
    return f"{size}B"


def _numbered_lines(
    f: BinaryIO, offset: int, limit: int, budget: int, *, file_size: int = 0
) -> tuple[list[str], int, int, bool, bool]:
    """Read lines [offset, offset+limit) of an open text file in `cat -n` style.

    Returns (formatted lines, last line shown, lines counted, budget_hit, partial_count).
    Stops early on large files (>1 MiB) once the requested slice or budget is satisfied.
    """
    out: list[str] = []
    used = 0
    total = 0
    last = offset - 1
    budget_hit = False
    in_long_line = False
    partial = False
    stop_early = file_size > _FULL_LINECOUNT_MAX_BYTES
    for piece in iter(lambda: f.readline(_READ_CHUNK), b""):
        if in_long_line:
            in_long_line = not piece.endswith(b"\n")
            continue
        total += 1
        # A short piece without a newline is the last line of the file, not a cut one.
        in_long_line = len(piece) == _READ_CHUNK and not piece.endswith(b"\n")
        if total < offset:
            continue
        if total >= offset + limit or budget_hit:
            if stop_early:
                partial = True
                break
            continue
        line = piece.decode("utf-8", errors="replace").removesuffix("\n").removesuffix("\r")
        if len(line) > _MAX_LINE_CHARS or in_long_line:
            line = line[:_MAX_LINE_CHARS] + " ... [line truncated]"
        entry = f"{total:>6}\t{line}"
        if out and used + len(entry) + 1 > budget:
            budget_hit = True
            if stop_early:
                partial = True
                break
            continue
        out.append(entry)
        used += len(entry) + 1
        last = total
    return out, last, total, budget_hit, partial


def _render_text(rel: str, f: BinaryIO, offset: int, limit: int, budget: int, *, file_size: int = 0) -> str:
    """Numbered view of an open text file with a header and continuation hints."""
    lines, last, total, budget_hit, partial = _numbered_lines(f, offset, limit, budget, file_size=file_size)
    if total == 0:
        return f"{rel}: (empty file)"
    if offset > total:
        raise ToolError(f"offset {offset} is past the end of {rel} ({total} lines)")
    total_label = f"{total}+ ({_human(file_size)})" if partial else str(total)
    parts = [f"{rel}: lines {offset}-{last} of {total_label}", *lines]
    if budget_hit:
        parts.append(f"(output size limit reached; continue with offset={last + 1})")
    elif partial or last < total:
        rem = f"{total - last} more lines" if not partial else "more lines"
        parts.append(f"({rem}; continue with offset={last + 1})")
    return "\n".join(parts)


def _read_text(f: BinaryIO, rel: str, max_bytes: int) -> str:
    """Whole open file as UTF-8 with line endings preserved. Raises ToolError for binary or oversized files."""
    size = os.fstat(f.fileno()).st_size
    if size > max_bytes:
        raise ToolError(f"{rel} is {_human(size)}, over the {_human(max_bytes)} read limit")
    data = read_at_most(f, max_bytes)
    if data is None:
        raise ToolError(f"{rel} is over the {_human(max_bytes)} read limit")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError(f"{rel} is not UTF-8 text; it cannot be edited as text") from exc


def _maybe_compress_image(data: bytes, mime: str) -> tuple[bytes, str]:
    """Downscale/compress large images if Pillow is available."""
    if len(data) <= _IMAGE_COMPRESS_THRESHOLD or mime == "image/gif":
        return data, mime
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
        return data, mime
    try:
        with Image.open(io.BytesIO(data)) as img:
            if max(img.size) > _IMAGE_MAX_DIM:
                img.thumbnail((_IMAGE_MAX_DIM, _IMAGE_MAX_DIM))
            buf = io.BytesIO()
            if img.mode in ("RGBA", "LA", "P"):
                img.save(buf, format="WEBP", quality=82)
                out_mime = "image/webp"
            else:
                img.convert("RGB").save(buf, format="JPEG", quality=82, optimize=True)
                out_mime = "image/jpeg"
            compressed = buf.getvalue()
            if len(compressed) < len(data):
                return compressed, out_mime
    except Exception:
        pass
    return data, mime


# Flags for opening directories and files below an already pinned directory descriptor.
_DIR_READ = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_FILE_READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_FILE_CREATE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC


def _copy_entry(src_dir: int, name: str, dst_dir: int, new_name: str) -> None:
    """Copy `name` in `src_dir` to `new_name` in `dst_dir`, recursing into directories.

    Works only on directory descriptors and never follows a symlink: links are copied as links,
    so neither side can be redirected outside while the copy runs. Permission bits and
    timestamps of files and directories are kept. Raises ToolError for FIFOs, sockets and
    devices; OSError for other failures (the copy may then be partial).
    """
    st = os.stat(name, dir_fd=src_dir, follow_symlinks=False)
    if stat.S_ISLNK(st.st_mode):
        os.symlink(os.readlink(name, dir_fd=src_dir), new_name, dir_fd=dst_dir)
        return
    if stat.S_ISDIR(st.st_mode):
        os.mkdir(new_name, 0o700, dir_fd=dst_dir)
        source = os.open(name, _DIR_READ, dir_fd=src_dir)
        try:
            target = os.open(new_name, _DIR_READ, dir_fd=dst_dir)
            try:
                with os.scandir(source) as it:
                    names = [entry.name for entry in it]
                for child in names:
                    _copy_entry(source, child, target, child)
                os.chmod(target, stat.S_IMODE(st.st_mode))
                os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns))
            finally:
                os.close(target)
        finally:
            os.close(source)
        return
    if not stat.S_ISREG(st.st_mode):
        raise ToolError(f"cannot copy {name}: not a regular file, directory or symlink")
    with os.fdopen(os.open(name, _FILE_READ, dir_fd=src_dir), "rb") as src:
        if not stat.S_ISREG(os.fstat(src.fileno()).st_mode):
            raise ToolError(f"cannot copy {name}: not a regular file")
        with os.fdopen(os.open(new_name, _FILE_CREATE, 0o600, dir_fd=dst_dir), "wb") as dst:
            shutil.copyfileobj(src, dst)
            os.chmod(dst.fileno(), stat.S_IMODE(st.st_mode))
            dst.flush()
            os.utime(dst.fileno(), ns=(st.st_atime_ns, st.st_mtime_ns))


def _diff(rel: str, before: str, after: str) -> str:
    diff = difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True), f"a/{rel}", f"b/{rel}", n=2
    )
    text = "".join(line if line.endswith("\n") else line + "\n" for line in diff)
    return clip(text.rstrip("\n"), _MAX_DIFF_CHARS) or "(no changes)"


def _closest_match_hint(content: str, old: str) -> str:
    """Find the most similar block in `content` to `old` so the agent can fix whitespace/typos in 1 turn."""
    c_lines = content.splitlines()
    o_lines = old.splitlines()
    if not c_lines or not o_lines:
        return ""
    win = max(1, len(o_lines))
    best_ratio = 0.0
    best_start = 0
    step = 1 if len(c_lines) <= 2000 else max(1, win // 2)
    old_joined = "\n".join(line.strip() for line in o_lines)
    for i in range(0, max(1, len(c_lines) - win + 1), step):
        cand_joined = "\n".join(line.strip() for line in c_lines[i : i + win])
        ratio = difflib.SequenceMatcher(None, old_joined, cand_joined).quick_ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_start = i
    if best_ratio < 0.45:
        return ""
    lo = max(0, best_start - 1)
    hi = min(len(c_lines), best_start + win + 1)
    snippet = "\n".join(f"{idx + 1:>6}\t{c_lines[idx][:200]}" for idx in range(lo, hi))
    return f"\nClosest match (L{lo + 1}-{hi}, similarity {best_ratio:.0%}):\n{snippet}"


def _replace(content: str, old: str, new: str, replace_all: bool, label: str) -> tuple[str, int]:
    """Apply one replacement with exact match first, then unique whitespace-tolerant fallback."""
    if not old:
        raise ToolError(f"{label}: old_string is empty; use write_file to create or replace a whole file")
    if old == new:
        raise ToolError(f"{label}: old_string and new_string are identical")
    count = content.count(old)
    if count == 0 and "\n" in old and "\r\n" in content and "\r\n" not in old:
        old, new = old.replace("\n", "\r\n"), new.replace("\r\n", "\n").replace("\n", "\r\n")
        count = content.count(old)
    if count == 1 or (count > 1 and replace_all):
        return (content.replace(old, new) if replace_all else content.replace(old, new, 1)), (
            count if replace_all else 1
        )
    if count > 1 and not replace_all:
        raise ToolError(
            f"{label}: old_string matches {count} places. Add surrounding lines to make it unique, "
            "or set replace_all=true."
        )

    # Whitespace-tolerant fallback (only when unique)
    if "\n" in old:
        eol = "\r\n" if "\r\n" in content else "\n"
        c_lines = content.splitlines(keepends=True)
        o_lines = old.splitlines()
        n = len(o_lines)
        for mode in ("rstrip", "strip"):
            norm_old = [ln.rstrip() if mode == "rstrip" else ln.strip() for ln in o_lines]
            hits: list[int] = []
            for i in range(len(c_lines) - n + 1):
                window = c_lines[i : i + n]
                norm_win = [
                    ln.rstrip("\r\n").rstrip() if mode == "rstrip" else ln.rstrip("\r\n").strip()
                    for ln in window
                ]
                if norm_win == norm_old:
                    hits.append(i)
            if len(hits) == 1:
                idx = hits[0]
                matched_block = "".join(c_lines[idx : idx + n])
                trailing = eol if matched_block.endswith(("\n", "\r\n")) and not new.endswith(("\n", "\r\n")) else ""
                replacement_text = new + trailing
                return content.replace(matched_block, replacement_text, 1), 1

    hint = _closest_match_hint(content, old)
    raise ToolError(
        f"{label}: old_string not found. Re-read the file and copy the text exactly, "
        f"including whitespace and indentation.{hint}"
    )


def _compact_summary(rel: str, before: str, after: str, total: int) -> str:
    b_lines = before.splitlines()
    a_lines = after.splitlines()
    sm = difflib.SequenceMatcher(None, b_lines, a_lines)
    added = 0
    removed = 0
    spans: list[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag in ("replace", "delete"):
            removed += i2 - i1
        if tag in ("replace", "insert"):
            added += j2 - j1
        s = j1 + 1
        e = max(s, j2)
        spans.append(f"L{s}" if s == e else f"L{s}-{e}")
    noun = "replacement" if total == 1 else "replacements"
    span_str = ", ".join(spans[:6]) + (", ..." if len(spans) > 6 else "")
    loc = f" ({span_str}, +{added}/-{removed})" if spans else ""
    return f"edited {rel}: {total} {noun}{loc}"


def _check_syntax(rel: str, text: str) -> str:
    """Quick post-edit syntax check; returns empty string if valid or unsupported."""
    if rel.endswith(".py"):
        try:
            ast.parse(text, filename=rel)
            return ""
        except SyntaxError as exc:
            return f"\n⚠ syntax warning: {exc.msg} at line {exc.lineno}"
    return ""


def _strip_components(path: str, strip: int) -> str | None:
    if path == "/dev/null":
        return None
    parts = path.split("/")
    if strip and len(parts) <= strip:
        return None
    return "/".join(parts[strip:])


def _unquote(path: str) -> str:
    if path.startswith('"') and path.endswith('"'):
        try:
            return shlex.split(path)[0]
        except ValueError:
            return path.strip('"')
    return path


def patch_paths(patch: str, strip: int) -> list[str]:
    """File paths a unified or git diff touches, after stripping `strip` leading components.

    A `---` line counts as a header only when followed by `+++` and then `@@`, so removed
    lines that start with `--` inside a hunk are not mistaken for headers.
    """
    # Split only on \n like git does; str.splitlines also breaks on \v, \f and others, which
    # would let a header git sees stay hidden from validation.
    lines = [line.removesuffix("\r") for line in patch.split("\n")]
    found: list[str] = []

    def add(raw: str | None) -> None:
        if raw and raw not in found:
            found.append(raw)

    for i, line in enumerate(lines):
        if line.startswith("diff --git "):
            rest = line[len("diff --git ") :]
            try:
                names = shlex.split(rest) if rest.startswith('"') else rest.split(" b/", 1)
            except ValueError:
                names = []
            if len(names) != 2:
                continue
            if not rest.startswith('"'):
                names[1] = "b/" + names[1]
            for name in names:
                add(_strip_components(name, strip))
        elif (
            line.startswith("--- ")
            and i + 2 < len(lines)
            and lines[i + 1].startswith("+++ ")
            and lines[i + 2].startswith("@@")
        ):
            for header in (line, lines[i + 1]):
                add(_strip_components(_unquote(header[4:].split("\t")[0].strip()), strip))
        elif line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            add(_unquote(line.split(" ", 2)[2].strip()))
    return found


T = TypeVar("T")


def _register(mcp: MCPServer, rt: Runtime) -> None:
    ws = rt.workspace
    limits = rt.config.limits
    worktrees = ws.root / ".dev-link" / "worktrees"
    # Edits read, change and rewrite a file; without this, parallel calls on one file lose updates.
    write_lock = threading.Lock()

    async def in_thread(fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Run blocking file work off the event loop.

        OS errors become ToolErrors with the reason and path; the SDK would otherwise hide
        everything but the tool name from the agent.
        """
        try:
            return await asyncio.to_thread(fn, *args, **kwargs)
        except OSError as exc:
            where = f": {ws.rel(Path(exc.filename))}" if exc.filename else ""
            raise ToolError(f"{exc.strerror or exc}{where}") from exc

    def entry_path(path: str) -> Path:
        """Resolve the parent through Workspace but keep the last component literal.

        Delete and move must act on a symlink itself, not on what it points to, and must be
        able to remove a link whose target is outside the workspace.
        """
        raw = str(path).strip() or "."
        if "\0" in raw:
            raise ToolError("path contains a NUL byte")
        literal = Path(raw)
        if raw.startswith("~"):
            with contextlib.suppress(RuntimeError):
                literal = literal.expanduser()
        candidate = literal if literal.is_absolute() else ws.root / literal
        # A symlink that points at the root is an ordinary entry; only the root itself is special.
        if literal.name in ("", ".", "..") or (not candidate.is_symlink() and candidate.resolve() == ws.root):
            return ws.resolve(raw)
        parent = ws.resolve(str(literal.parent))
        return parent / literal.name

    def require_file(path: str) -> tuple[Path, str]:
        target = ws.resolve(path, must_exist=True)
        rel = ws.rel(target)
        if target.is_dir():
            raise ToolError(f"{rel} is a directory; use list_dir or tree")
        if not target.is_file():
            raise ToolError(f"{rel} is not a regular file")
        return target, rel

    def read_one(path: str, offset: int, limit: int, budget: int) -> str:
        target, rel = require_file(path)
        with ws.open_file(target) as f:
            if _is_binary(_sniff(f)):
                size = _human(os.fstat(f.fileno()).st_size)
                raise ToolError(f"{rel} is a binary file ({size}); use file_info to inspect it")
            file_size = os.fstat(f.fileno()).st_size
            return _render_text(rel, f, offset, limit, budget, file_size=file_size)

    def read_file_sync(path: str, offset: int, limit: int) -> str | types.ImageContent:
        target, rel = require_file(path)
        mime = _IMAGE_TYPES.get(target.suffix.lower())
        if mime:
            data = read_image(target, rel)
            data, mime = _maybe_compress_image(data, mime)
            return types.ImageContent(type="image", data=base64.b64encode(data).decode(), mime_type=mime)
        with ws.open_file(target) as f:
            if _is_binary(_sniff(f)):
                size = _human(os.fstat(f.fileno()).st_size)
                raise ToolError(f"{rel} is a binary file ({size}); use file_info to inspect it")
            file_size = os.fstat(f.fileno()).st_size
            return _render_text(rel, f, offset, limit, limits.max_output_bytes, file_size=file_size)

    def read_image(target: Path, rel: str) -> bytes:
        with ws.open_file(target) as f:
            size = os.fstat(f.fileno()).st_size
            data = None if size > limits.max_read_bytes else read_at_most(f, limits.max_read_bytes)
            if data is None:
                raise ToolError(f"{rel} is {_human(size)}, over the {_human(limits.max_read_bytes)} read limit")
            return data

    @mcp.tool(annotations=READ_ONLY)
    async def read_file(
        path: Annotated[str, Field(description="Relative to the workspace root.")],
        offset: Annotated[int, Field(ge=1, description="First line to return (1-based).")] = 1,
        limit: Annotated[int, Field(ge=1, le=100_000, description="Maximum number of lines to return.")] = 2000,
    ) -> str | types.ImageContent:
        """Read a text file as numbered lines (`cat -n` style) with the total line count. Output
        stops at the output cap with the offset to continue from; lines over 2000 characters are
        cut. PNG, JPEG, GIF and WebP files up to the read limit are returned as images. Other
        binary files are refused."""
        return await in_thread(read_file_sync, path, offset, limit)

    @mcp.tool(annotations=READ_ONLY)
    async def read_many_files(
        paths: Annotated[
            list[str],
            Field(
                min_length=1,
                max_length=100,
                description="Paths or ranged slices like 'src/app.py:40-110' or 'src/app.py:40'.",
            ),
        ],
        limit_per_file: Annotated[int, Field(ge=1, le=100_000, description="Maximum lines per file.")] = 500,
    ) -> str:
        """Read several text files (or line ranges like 'path:start-end') in one call.
        A file that cannot be read gets an inline error and the rest are still returned."""

        def parse_spec(spec: str) -> tuple[str, int, int]:
            m = _RANGE_RE.match(spec)
            if m and not (ws.root / spec).exists():
                p, s_str, e_str = m.group(1), m.group(2), m.group(3)
                start = max(1, int(s_str))
                if e_str is not None:
                    end = max(start, int(e_str))
                    return p, start, end - start + 1
                return p, start, limit_per_file
            return spec, 1, limit_per_file

        def run() -> str:
            budget = limits.max_output_bytes
            sections: list[str] = []
            for spec in paths:
                if budget <= 0:
                    sections.append(f"==> {spec} <==\n(skipped: output size limit reached; read it separately)")
                    continue
                path, off, lim = parse_spec(spec)
                try:
                    target, _ = require_file(path)
                    if target.suffix.lower() in _IMAGE_TYPES:
                        body = "(image file; use read_file to view it)"
                    else:
                        body = read_one(path, off, lim, budget)
                except ToolError as exc:
                    body = f"error: {exc}"
                except OSError as exc:
                    body = f"error: {exc.strerror or exc}"
                budget -= len(body)
                sections.append(f"==> {spec} <==\n{body}")
            return "\n\n".join(sections)

        return await in_thread(run)

    @mcp.tool(annotations=DESTRUCTIVE)
    async def write_file(
        path: Annotated[str, Field(description="Relative to the workspace root.")],
        content: Annotated[str, Field(description="Full new file content (UTF-8). Line endings are kept as given.")],
        create_dirs: Annotated[bool, Field(description="Create missing parent directories.")] = True,
    ) -> str:
        """Create a file or replace its whole content; use edit_file or multi_edit to change part of
        a file. An existing file is replaced atomically and keeps its permissions."""

        def run() -> str:
            target = ws.resolve(path)
            rel = ws.rel(target)
            if target.is_dir():
                raise ToolError(f"{rel} is a directory")
            if not target.parent.is_dir():
                if not create_dirs:
                    raise ToolError(f"parent directory of {rel} does not exist; set create_dirs=true")
                ws.make_dirs(target.parent)
            with write_lock:
                existed = ws.write_file(target, content.encode("utf-8"))
            size = len(content.encode("utf-8"))
            line_count = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
            diag = (
                check_file(ws.root, target, rel, content, timeout_s=rt.config.tools.diagnostics_timeout_s)
                if rt.config.tools.auto_diagnostics
                else ""
            )
            return f"{'overwrote' if existed else 'created'} {rel} ({size} bytes, {line_count} lines){diag}"

        return await in_thread(run)

    def edit(path: str, edits: list[EditSpec], *, show_diff: bool = False) -> str:
        target, rel = require_file(path)
        with write_lock:
            with ws.open_file(target) as f:
                before = _read_text(f, rel, limits.max_read_bytes)
            after = before
            total = 0
            for index, spec in enumerate(edits, 1):
                label = f"edit {index}" if len(edits) > 1 else "edit"
                after, count = _replace(after, spec.old_string, spec.new_string, spec.replace_all, label)
                total += count
            ws.write_file(target, after.encode("utf-8"))
        summary = _compact_summary(rel, before, after, total)
        syntax_warn = (
            check_file(ws.root, target, rel, after, timeout_s=rt.config.tools.diagnostics_timeout_s)
            if rt.config.tools.auto_diagnostics
            else _check_syntax(rel, after)
        )
        if show_diff:
            return f"{summary}{syntax_warn}\n{_diff(rel, before, after)}"
        return f"{summary}{syntax_warn}"

    @mcp.tool(annotations=WRITE)
    async def edit_file(
        path: Annotated[str, Field(description="Relative to the workspace root.")],
        old_string: Annotated[str | None, Field(description="Exact text to replace (for single edit).")] = None,
        new_string: Annotated[str | None, Field(description="Replacement text (for single edit).")] = None,
        replace_all: Annotated[bool, Field(description="Replace every occurrence.")] = False,
        edits: Annotated[
            list[EditSpec] | None,
            Field(description="Optional list of edits applied atomically in order (instead of old_string/new_string)."),
        ] = None,
        show_diff: Annotated[
            bool | None, Field(description="Include unified diff in output (defaults to compact when compact_output=true).")
        ] = None,
    ) -> str:
        """Edit a file with exact or atomic multi-edit replacements (with unique whitespace fallback
        and closest-match hint on error). Returns a compact summary when compact_output is enabled."""
        if edits:
            specs = edits
        elif old_string is not None and new_string is not None:
            specs = [EditSpec(old_string=old_string, new_string=new_string, replace_all=replace_all)]
        else:
            raise ToolError("provide either (old_string, new_string) or edits")
        include_diff = (not rt.config.tools.compact_output) if show_diff is None else show_diff
        return await in_thread(edit, path, specs, show_diff=include_diff)

    @mcp.tool(annotations=WRITE)
    async def multi_edit(
        path: Annotated[str, Field(description="Relative to the workspace root.")],
        edits: Annotated[
            list[EditSpec], Field(min_length=1, description="Edits applied in order; each sees the previous result.")
        ],
    ) -> str:
        """Apply several exact-string edits to one file, all or nothing: if any edit fails, the file
        is left unchanged and the error names the edit."""
        return await in_thread(edit, path, edits, show_diff=True)

    def stage(changes: list[FileChange]) -> tuple[dict[Path, bytes | None], list[str]]:
        """Work out the new bytes of every path the changes touch (None deletes it), writing nothing.

        Changes apply in order, so a later section sees what an earlier one did to the same file.
        Every check that a write could fail on (directories in the way, text that is not valid
        UTF-8) happens here. Returns the staged contents and one summary line per change. Raises
        ToolError naming the file when a change cannot be applied.
        """
        staged: dict[Path, bytes | None] = {}
        summary: list[str] = []

        def current(target: Path, rel: str) -> str | None:
            if target in staged:
                data = staged[target]
                return None if data is None else data.decode("utf-8")
            if not target.exists():
                return None
            if not target.is_file():
                raise ToolError(f"{rel} is not a regular file")
            with ws.open_file(target) as f:
                return _read_text(f, rel, limits.max_read_bytes)

        def resolve(path: str) -> tuple[Path, str]:
            target = ws.resolve(path)
            if target == ws.root:
                raise ToolError(f"patch path '{path}' is the workspace root, not a file")
            return target, ws.rel(target)

        def put(target: Path, rel: str, text: str) -> None:
            if target.is_dir():
                raise ToolError(f"{rel} is a directory")
            parent = target.parent
            while parent != ws.root and not parent.exists() and staged.get(parent) is None:
                parent = parent.parent
            if staged.get(parent) is not None or not parent.is_dir():
                raise ToolError(f"cannot create {rel}: {ws.rel(parent)} is not a directory")
            try:
                staged[target] = text.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ToolError(f"{rel}: the patch text is not valid UTF-8 ({exc.reason})") from exc

        def remove(path: str) -> str:
            # The link itself is deleted, never what it points to, like delete_path.
            entry = entry_path(path)
            rel = ws.rel(entry)
            if entry == ws.root:
                raise ToolError(f"patch path '{path}' is the workspace root, not a file")
            if entry in staged:
                if staged[entry] is None:
                    raise ToolError(f"cannot delete {rel}: an earlier section already removed it")
            elif not entry.is_symlink():
                if not entry.exists():
                    raise ToolError(f"cannot delete {rel}: it does not exist")
                if not entry.is_file():
                    raise ToolError(f"cannot delete {rel}: it is not a regular file")
            staged[entry] = None
            return rel

        for change in changes:
            if change.action == "delete":
                summary.append(f"deleted {remove(change.path)}")
                continue
            target, rel = resolve(change.path)
            if change.action == "add":
                put(target, rel, change.content)
                summary.append(f"added {rel}")
                continue
            before = current(target, rel)
            verb = "updated"
            if before is None:
                # Only SEARCH/REPLACE blocks with an empty SEARCH part may create a file.
                if not change.hunks or any(hunk.old for hunk in change.hunks):
                    raise ToolError(f"cannot update {rel}: it does not exist")
                before, verb = "", "added"
            after = apply_hunks(before, change.hunks, rel)
            if change.move_to:
                dest, dest_rel = resolve(change.move_to)
                if dest != target:
                    remove(change.path)
                put(dest, dest_rel, after)
                summary.append(f"moved {rel} -> {dest_rel}")
            else:
                put(target, rel, after)
                summary.append(f"{verb} {rel}")
        return staged, summary

    def apply_changes(changes: list[FileChange], dry_run: bool) -> str:
        with write_lock:
            try:
                staged, summary = stage(changes)
            except ToolError as exc:
                raise ToolError(f"patch does not apply; nothing was changed\n{exc}") from exc
            if not dry_run:
                for target, data in staged.items():
                    if data is not None:
                        ws.make_dirs(target.parent)
                        ws.write_file(target, data)
                for target, data in staged.items():
                    if data is None and (target.exists() or target.is_symlink()):
                        with ws.dir_fd(target.parent) as parent:
                            os.unlink(target.name, dir_fd=parent)
        verb = "applies cleanly to" if dry_run else "applied to"
        listing = "\n".join(f"  {line}" for line in summary)
        return f"patch {verb} {len(summary)} path(s):\n{listing}"

    async def git_apply(patch: str, paths: list[str], strip: int, dry_run: bool) -> str:
        for p in paths:
            ws.resolve(p)
        root = ws.root
        argv = ["git", "apply", "--verbose", "--recount", "--whitespace=nowarn", f"-p{strip}"]
        if dry_run:
            argv.append("--check")
        argv.append("-")
        # Stop git from finding a repository above the workspace when the sandbox is off.
        env = {"GIT_CEILING_DIRECTORIES": str(root.parent)}
        result = await rt.sandbox.run(argv, cwd=root, stdin=patch, timeout_s=60, env=env)
        output = (result.stderr + result.stdout).strip()
        if not result.ok:
            raise ToolError(f"patch does not apply; nothing was changed\n{clip(output, limits.max_output_bytes)}")
        verb = "applies cleanly to" if dry_run else "applied to"
        listing = "\n".join(f"  {p}" for p in paths)
        return f"patch {verb} {len(paths)} path(s):\n{listing}\n{clip(output, limits.max_output_bytes)}".rstrip()

    @mcp.tool(annotations=DESTRUCTIVE)
    async def apply_patch(
        patch: Annotated[
            str, Field(description="The patch, in any of the formats listed above; may touch many files.")
        ],
        dry_run: Annotated[bool, Field(description="Only check that the patch applies; change nothing.")] = False,
        strip: Annotated[
            int | None,
            Field(
                ge=0,
                le=10,
                description="Leading path components to drop from unified-diff paths. "
                "Default: 1 when they start with a/ and b/, else 0.",
            ),
        ] = None,
    ) -> str:
        """Apply a patch to files in the workspace. Accepts a unified diff (git diff or diff -u),
        OpenAI's `*** Begin Patch` format, or SEARCH/REPLACE blocks with the file path on the line
        before each block. A markdown fence around the whole patch is ignored. Unified diffs with
        numbered @@ headers go through `git apply` (also outside git repos; renames work and
        slightly wrong line counts still apply). Other patches are placed by their text, tolerating
        whitespace differences; a SEARCH part must match exactly one place. Paths are relative to
        the workspace root. Every change is checked before any file is written."""
        text = unwrap(patch)
        kind = detect_format(text)
        levels = 0
        if kind is None or kind == "unified":
            levels = default_strip(text) if strip is None else strip
            paths = patch_paths(text, levels)
            if not paths:
                raise ToolError(
                    "no patch found. Send a unified diff ('--- a/path', '+++ b/path', '@@' hunks), "
                    "OpenAI's '*** Begin Patch' format, or SEARCH/REPLACE blocks after a file path line"
                )
            if not has_unnumbered_hunks(text):
                return await git_apply(text, paths, levels, dry_run)
        try:
            if kind == "openai":
                changes = parse_openai_patch(text)
            elif kind == "search_replace":
                changes = parse_search_replace(text)
            else:
                changes = parse_unnumbered_diff(text, levels)
        except ToolError as exc:
            raise ToolError(f"could not read the patch; nothing was changed\n{exc}") from exc
        return await in_thread(apply_changes, changes, dry_run)

    @mcp.tool(annotations=READ_ONLY)
    async def list_dir(
        path: Annotated[str, Field(description="Relative to the workspace root.")] = ".",
        show_hidden: Annotated[bool, Field(description="Include entries whose names start with a dot.")] = False,
    ) -> str:
        """List one directory: directories first, then files with sizes, and symlinks with their
        targets. Use tree for a recursive view."""

        def run() -> str:
            target = ws.resolve(path, must_exist=True)
            rel = ws.rel(target)
            if not target.is_dir():
                raise ToolError(f"{rel} is not a directory; use file_info or read_file")
            hidden = 0
            rows: list[str] = []
            with ws.open_dir(target) as fd:
                with os.scandir(fd) as it:
                    entries = sorted(it, key=lambda e: (not e.is_dir(), e.name.lower()))
                for entry in entries:
                    if entry.name.startswith(".") and not show_hidden:
                        hidden += 1
                        continue
                    if entry.is_symlink():
                        rows.append(f"link {'':>8} {entry.name} -> {os.readlink(entry.name, dir_fd=fd)}")
                    elif entry.is_dir():
                        rows.append(f"dir  {'':>8} {entry.name}/")
                    else:
                        try:
                            size = _human(entry.stat().st_size)
                        except OSError:
                            size = "?"
                        rows.append(f"file {size:>8} {entry.name}")
            summary = f"{rel}: {len(rows)} entries"
            if hidden:
                summary += f" ({hidden} hidden; set show_hidden=true to see them)"
            return clip("\n".join([summary, *rows]), limits.max_output_bytes)

        return await in_thread(run)

    @mcp.tool(annotations=READ_ONLY)
    async def tree(
        path: Annotated[str, Field(description="Relative to the workspace root.")] = ".",
        max_depth: Annotated[int, Field(ge=1, le=20, description="How many directory levels to descend.")] = 3,
        max_entries: Annotated[int, Field(ge=1, le=10_000, description="Stop after this many entries.")] = 500,
    ) -> str:
        """Recursive directory listing. Generated and vendored directories (.git, node_modules, .venv,
        __pycache__, dist, build, target, caches) are listed as skipped, symlinks are not followed,
        and directories at max_depth end with '/ ...'."""

        def run() -> str:
            target = ws.resolve(path, must_exist=True)
            if not target.is_dir():
                raise ToolError(f"{ws.rel(target)} is not a directory")
            lines = [f"{ws.rel(target)}/"]
            count = 0
            truncated = False

            def walk(fd: int, directory: Path, depth: int) -> None:
                """List `directory` through its open descriptor; children are opened without following links."""
                nonlocal count, truncated
                try:
                    with os.scandir(fd) as it:
                        entries = sorted(it, key=lambda e: (not e.is_dir(), e.name.lower()))
                except OSError as exc:
                    lines.append(f"{'  ' * depth}(unreadable: {exc.strerror})")
                    return
                for entry in entries:
                    if count >= max_entries:
                        truncated = True
                        return
                    count += 1
                    indent = "  " * depth
                    if entry.is_symlink():
                        lines.append(f"{indent}{entry.name} -> {os.readlink(entry.name, dir_fd=fd)}")
                    elif entry.is_dir():
                        if entry.name in _TREE_SKIP or directory / entry.name == worktrees:
                            lines.append(f"{indent}{entry.name}/ (skipped)")
                        elif depth >= max_depth:
                            lines.append(f"{indent}{entry.name}/ ...")
                        else:
                            lines.append(f"{indent}{entry.name}/")
                            try:
                                child = os.open(entry.name, _DIR_READ, dir_fd=fd)
                            except OSError as exc:
                                lines.append(f"{indent}  (unreadable: {exc.strerror})")
                                continue
                            try:
                                walk(child, directory / entry.name, depth + 1)
                            finally:
                                os.close(child)
                            if truncated:
                                return
                    else:
                        lines.append(f"{indent}{entry.name}")

            with ws.open_dir(target) as top:
                walk(top, target, 1)
            if truncated:
                lines.append(f"(stopped at {max_entries} entries; narrow the path or raise max_entries)")
            return clip("\n".join(lines), limits.max_output_bytes)

        return await in_thread(run)

    @mcp.tool(annotations=READ_ONLY)
    async def file_info(
        path: Annotated[str, Field(description="Relative to the workspace root.")],
    ) -> dict[str, Any]:
        """Metadata for a path: type, size, modification time, permissions, MIME guess, whether it is
        binary, line count for text files up to the read limit, entry count for directories, and
        symlink target."""

        def run() -> dict[str, Any]:
            link = entry_path(path)
            link_target = None
            if link != ws.root and link.is_symlink():
                with ws.dir_fd(link.parent) as parent:
                    link_target = os.readlink(link.name, dir_fd=parent)
            target = ws.resolve(path, must_exist=True)
            extra: dict[str, Any] = {}
            if target.is_dir():
                with ws.open_dir(target) as fd:
                    st = os.fstat(fd)
                    with os.scandir(fd) as it:
                        extra["entries"] = sum(1 for _ in it)
            elif target.is_file():
                with ws.open_file(target) as f:
                    st = os.fstat(f.fileno())
                    extra["mime_type"] = mimetypes.guess_type(target.name)[0]
                    extra["binary"] = _is_binary(_sniff(f))
                    if not extra["binary"] and st.st_size <= limits.max_read_bytes:
                        _, _, extra["lines"], _, _ = _numbered_lines(f, 1, 1, 0)
            else:
                with ws.dir_fd(target.parent) as parent:
                    st = os.stat(target.name, dir_fd=parent, follow_symlinks=False)
            kind = "directory" if stat.S_ISDIR(st.st_mode) else "file" if stat.S_ISREG(st.st_mode) else "other"
            info: dict[str, Any] = {
                "path": ws.rel(target),
                "type": kind,
                "size": st.st_size,
                "modified": datetime.fromtimestamp(st.st_mtime, UTC).isoformat(timespec="seconds"),
                "mode": oct(stat.S_IMODE(st.st_mode)),
            }
            if link_target is not None:
                info["symlink"] = {"path": ws.rel(link), "target": link_target}
            info.update(extra)
            return info

        return await in_thread(run)

    @mcp.tool(annotations=WRITE)
    async def make_dir(
        path: Annotated[str, Field(description="Directory to create, relative to the workspace root.")],
    ) -> str:
        """Create a directory and any missing parents. Succeeds if it already exists."""

        def run() -> str:
            target = ws.resolve(path)
            rel = ws.rel(target)
            if target.exists() and not target.is_dir():
                raise ToolError(f"{rel} exists and is not a directory")
            if target.is_dir():
                return f"{rel} already exists"
            ws.make_dirs(target)
            return f"created {rel}/"

        return await in_thread(run)

    def prepare_destination(src: Path, dst: Path, overwrite: bool) -> None:
        """Check a move or copy destination and clear it when overwriting is allowed."""
        rel = ws.rel(dst)
        if dst == ws.root:
            raise ToolError("destination cannot be the workspace root")
        if src.is_dir() and not src.is_symlink() and dst.is_relative_to(src):
            raise ToolError(f"cannot put {ws.rel(src)} inside itself ({rel})")
        if src.is_relative_to(dst):
            raise ToolError(f"{rel} contains the source {ws.rel(src)}; replacing it would destroy the source")
        ws.make_dirs(dst.parent)
        with ws.dir_fd(dst.parent) as parent:
            try:
                st = os.stat(dst.name, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                return
            if not overwrite:
                raise ToolError(f"{rel} already exists; set overwrite=true to replace it")
            if stat.S_ISDIR(st.st_mode):
                shutil.rmtree(dst.name, dir_fd=parent)
            else:
                os.unlink(dst.name, dir_fd=parent)

    @mcp.tool(annotations=DESTRUCTIVE)
    async def move_path(
        src: Annotated[str, Field(description="File, directory or symlink to move.")],
        dst: Annotated[str, Field(description="Full destination path (not a directory to move into).")],
        overwrite: Annotated[bool, Field(description="Replace an existing destination.")] = False,
    ) -> str:
        """Move or rename a file, directory or symlink. `dst` is the new path itself. Missing parent
        directories are created. Fails if `dst` exists unless overwrite=true. Symlinks are moved as
        links."""

        def run() -> str:
            source = entry_path(src)
            if source == ws.root:
                raise ToolError("cannot move the workspace root")
            if not source.exists() and not source.is_symlink():
                raise ToolError(f"path does not exist: {ws.rel(source)}")
            target = entry_path(dst)
            if target == source:
                raise ToolError("source and destination are the same path")
            prepare_destination(source, target, overwrite)
            with ws.dir_fd(source.parent) as src_dir, ws.dir_fd(target.parent) as dst_dir:
                try:
                    os.rename(source.name, target.name, src_dir_fd=src_dir, dst_dir_fd=dst_dir)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    # A mount inside the workspace: copy, then remove the original like `mv` does.
                    _copy_entry(src_dir, source.name, dst_dir, target.name)
                    if stat.S_ISDIR(os.stat(source.name, dir_fd=src_dir, follow_symlinks=False).st_mode):
                        shutil.rmtree(source.name, dir_fd=src_dir)
                    else:
                        os.unlink(source.name, dir_fd=src_dir)
            return f"moved {ws.rel(source)} -> {ws.rel(target)}"

        return await in_thread(run)

    @mcp.tool(annotations=DESTRUCTIVE)
    async def copy_path(
        src: Annotated[str, Field(description="File or directory to copy.")],
        dst: Annotated[str, Field(description="Full destination path (not a directory to copy into).")],
        overwrite: Annotated[bool, Field(description="Replace an existing destination.")] = False,
    ) -> str:
        """Copy a file or a whole directory tree, keeping timestamps and permissions. `dst` is the new
        path itself. Symlinks inside a copied directory are copied as links. Fails if `dst` exists
        unless overwrite=true."""

        def run() -> str:
            source = ws.resolve(src, must_exist=True)
            target = entry_path(dst)
            if target == source:
                raise ToolError("source and destination are the same path")
            prepare_destination(source, target, overwrite)
            # Links inside a copied directory stay links; following them could copy files from outside.
            with ws.dir_fd(source.parent) as src_dir, ws.dir_fd(target.parent) as dst_dir:
                _copy_entry(src_dir, source.name, dst_dir, target.name)
            return f"copied {ws.rel(source)} -> {ws.rel(target)}"

        return await in_thread(run)

    @mcp.tool(annotations=DESTRUCTIVE)
    async def delete_path(
        path: Annotated[str, Field(description="File, directory or symlink to delete.")],
        recursive: Annotated[bool, Field(description="Required to delete a non-empty directory.")] = False,
    ) -> str:
        """Delete a file, symlink (the link only, never its target) or directory. A non-empty directory
        needs recursive=true. The workspace root cannot be deleted. There is no undo outside
        checkpoints or git."""

        def run() -> str:
            target = entry_path(path)
            if target == ws.root:
                raise ToolError("refusing to delete the workspace root")
            rel = ws.rel(target)
            if not target.parent.is_dir():
                raise ToolError(f"path does not exist: {rel}")
            with ws.dir_fd(target.parent) as parent:
                try:
                    st = os.stat(target.name, dir_fd=parent, follow_symlinks=False)
                except FileNotFoundError:
                    raise ToolError(f"path does not exist: {rel}") from None
                if not stat.S_ISDIR(st.st_mode):
                    os.unlink(target.name, dir_fd=parent)
                    return f"deleted {rel}"
                if recursive:
                    shutil.rmtree(target.name, dir_fd=parent)
                    return f"deleted directory {rel}/ and its contents"
                try:
                    os.rmdir(target.name, dir_fd=parent)
                except OSError as exc:
                    raise ToolError(f"{rel}/ is not empty; set recursive=true to delete it and its contents") from exc
                return f"deleted empty directory {rel}/"

        return await in_thread(run)


class FilesGroup(ToolGroup):
    """Reading, writing, editing and organising files inside the workspace."""

    name = "files"

    def register(self, mcp: MCPServer) -> None:
        _register(mcp, self.rt)
