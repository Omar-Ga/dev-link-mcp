"""Fast, fail-open post-edit syntax, lint, and type diagnostics."""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import yaml

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_RUFF_SUMMARY_RE = re.compile(r"^(?:Found \d+ error|\[\*\] \d+ fixable)")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _format_output(tool: str, lines: list[str], *, max_lines: int, max_chars: int) -> str:
    cleaned = [_strip_ansi(line).rstrip() for line in lines if line.strip()]
    if not cleaned:
        return ""
    extra = 0
    if len(cleaned) > max_lines:
        extra = len(cleaned) - max_lines
        cleaned = cleaned[:max_lines]
    body = "\n".join(cleaned)
    if len(body) > max_chars:
        body = body[:max_chars].rstrip() + "\n... (truncated)"
    elif extra > 0:
        body += f"\n... (+{extra} more)"
    return f"\n⚠ diagnostics ({tool}):\n{body}"


def _find_up(ws_root: Path, start: Path, candidates: list[str]) -> tuple[Path | None, Path]:
    """Walk from `start` up to `ws_root` inclusive looking for any relative path in `candidates`."""
    root = ws_root.resolve()
    cur = start.resolve()
    if cur.is_file():
        cur = cur.parent
    while True:
        for rel in candidates:
            cand = cur / rel
            if cand.exists():
                return cand, cur
        if cur == root or cur.parent == cur:
            break
        try:
            cur.parent.relative_to(root)
        except ValueError:
            if cur != root:
                break
        cur = cur.parent
    return None, root


def _run_cmd(cmd: list[str], *, cwd: Path, timeout_s: float) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=timeout_s,
    )
    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
    return proc.returncode, combined


def _has_ruff_config(ws_root: Path, target: Path) -> bool:
    cfg, _ = _find_up(ws_root, target.parent, ["ruff.toml", ".ruff.toml"])
    if cfg is not None:
        return True
    pyproj, _ = _find_up(ws_root, target.parent, ["pyproject.toml"])
    if pyproj is not None:
        try:
            return "[tool.ruff]" in pyproj.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return False
    return False


def _check_python(ws_root: Path, target: Path, rel: str, text: str, *, timeout_s: float, max_lines: int, max_chars: int) -> str:
    try:
        ast.parse(text, filename=rel)
    except SyntaxError as exc:
        return f"\n⚠ diagnostics (python): {exc.msg} at line {exc.lineno}"

    ruff_path, _ = _find_up(ws_root, target.parent, [".venv/bin/ruff", "venv/bin/ruff"])
    ruff_bin = str(ruff_path) if ruff_path else shutil.which("ruff")
    if ruff_bin:
        cmd = [ruff_bin, "check", "--no-fix", "--output-format", "concise"]
        if not _has_ruff_config(ws_root, target):
            cmd.extend(["--select", "E9,F63,F7,F82,F401,F841"])
        cmd.append(str(target))
        rc, out = _run_cmd(cmd, cwd=ws_root, timeout_s=timeout_s)
        if rc != 0 and out.strip():
            lines = [
                ln for ln in out.splitlines()
                if ln.strip() and not _RUFF_SUMMARY_RE.match(ln.strip())
            ]
            if lines:
                return _format_output("ruff", lines, max_lines=max_lines, max_chars=max_chars)

    pyright_path, _ = _find_up(
        ws_root,
        target.parent,
        [".venv/bin/basedpyright", ".venv/bin/pyright", "venv/bin/basedpyright", "venv/bin/pyright"],
    )
    if pyright_path:
        pyright_bin = str(pyright_path)
        is_based = pyright_path.name == "basedpyright"
    else:
        based = shutil.which("basedpyright")
        if based:
            pyright_bin = based
            is_based = True
        else:
            pyright_bin = shutil.which("pyright") or ""
            is_based = False

    if pyright_bin:
        cmd = [pyright_bin, "--level", "error", str(target)] if is_based else [pyright_bin, str(target)]
        rc, out = _run_cmd(cmd, cwd=ws_root, timeout_s=timeout_s)
        if rc != 0 and out.strip():
            name = target.name
            lines = [
                ln for ln in out.splitlines()
                if ("error:" in ln or " - error:" in ln) and (name in ln or rel in ln)
            ]
            if lines:
                tool_name = "basedpyright" if is_based else "pyright"
                return _format_output(tool_name, lines, max_lines=max_lines, max_chars=max_chars)

    return ""


def _check_typescript(ws_root: Path, target: Path, *, timeout_s: float, max_lines: int, max_chars: int) -> str:
    biome_path, _ = _find_up(ws_root, target.parent, ["node_modules/.bin/biome"])
    if biome_path:
        rc, out = _run_cmd(
            [str(biome_path), "lint", "--diagnostic-level=error", str(target)],
            cwd=ws_root,
            timeout_s=timeout_s,
        )
        if rc != 0 and out.strip():
            return _format_output("biome", out.splitlines(), max_lines=max_lines, max_chars=max_chars)

    tsconfig, ts_dir = _find_up(ws_root, target.parent, ["tsconfig.json"])
    if tsconfig is None:
        return ""

    tsc_path, _ = _find_up(ws_root, target.parent, ["node_modules/.bin/tsc"])
    tsc_bin = str(tsc_path) if tsc_path else shutil.which("tsc")
    if not tsc_bin:
        return ""

    rc, out = _run_cmd([tsc_bin, "--noEmit", "--pretty", "false"], cwd=ts_dir, timeout_s=timeout_s)
    if rc != 0 and out.strip():
        try:
            rel_to_ts = str(target.resolve().relative_to(ts_dir.resolve())).replace("\\", "/")
        except ValueError:
            rel_to_ts = target.name
        name = target.name
        lines = [
            ln for ln in out.splitlines()
            if "error TS" in ln and (rel_to_ts in ln or name in ln)
        ]
        if lines:
            return _format_output("tsc", lines, max_lines=max_lines, max_chars=max_chars)
    return ""


def _check_javascript(ws_root: Path, target: Path, suffix: str, *, timeout_s: float, max_lines: int, max_chars: int) -> str:
    biome_path, _ = _find_up(ws_root, target.parent, ["node_modules/.bin/biome"])
    if biome_path:
        rc, out = _run_cmd(
            [str(biome_path), "lint", "--diagnostic-level=error", str(target)],
            cwd=ws_root,
            timeout_s=timeout_s,
        )
        if rc != 0 and out.strip():
            return _format_output("biome", out.splitlines(), max_lines=max_lines, max_chars=max_chars)
        return ""

    if suffix != ".jsx":
        node_bin = shutil.which("node")
        if node_bin:
            rc, out = _run_cmd([node_bin, "--check", str(target)], cwd=ws_root, timeout_s=timeout_s)
            if rc != 0 and out.strip():
                return _format_output("node", out.splitlines(), max_lines=max_lines, max_chars=max_chars)
    return ""


def _check_rust(ws_root: Path, target: Path, rel: str, *, timeout_s: float, max_lines: int, max_chars: int) -> str:
    cargo_toml, crate_dir = _find_up(ws_root, target.parent, ["Cargo.toml"])
    if cargo_toml is None:
        return ""
    cargo_bin = shutil.which("cargo")
    if not cargo_bin:
        return ""
    rc, out = _run_cmd(
        [cargo_bin, "check", "--message-format=short", "--quiet"],
        cwd=crate_dir,
        timeout_s=timeout_s,
    )
    if rc != 0 and out.strip():
        all_errors = [ln for ln in out.splitlines() if ": error" in ln]
        if not all_errors:
            return ""
        name = target.name
        matching = [ln for ln in all_errors if rel in ln or name in ln]
        chosen = matching if matching else all_errors
        return _format_output("cargo", chosen, max_lines=max_lines, max_chars=max_chars)
    return ""


def _check_go(target: Path, *, timeout_s: float, max_lines: int, max_chars: int) -> str:
    go_bin = shutil.which("go")
    if not go_bin:
        return ""
    rc, out = _run_cmd([go_bin, "vet", "."], cwd=target.parent, timeout_s=timeout_s)
    if rc != 0 and out.strip():
        return _format_output("go vet", out.splitlines(), max_lines=max_lines, max_chars=max_chars)
    return ""


def _check_shell(ws_root: Path, target: Path, *, timeout_s: float, max_lines: int, max_chars: int) -> str:
    bash_bin = shutil.which("bash")
    if not bash_bin:
        return ""
    rc, out = _run_cmd([bash_bin, "-n", str(target)], cwd=ws_root, timeout_s=timeout_s)
    if rc != 0 and out.strip():
        return _format_output("bash", out.splitlines(), max_lines=max_lines, max_chars=max_chars)
    return ""


def _check_cpp(ws_root: Path, target: Path, *, timeout_s: float, max_lines: int, max_chars: int) -> str:
    clangd_bin = shutil.which("clangd")
    if not clangd_bin:
        return ""
    if not ((ws_root / "compile_commands.json").is_file() or (ws_root / "build" / "compile_commands.json").is_file()):
        return ""
    rc, out = _run_cmd([clangd_bin, f"--check={target}"], cwd=ws_root, timeout_s=timeout_s)
    if rc != 0 and out.strip():
        lines = [ln for ln in out.splitlines() if "E[" in ln]
        if lines:
            return _format_output("clangd", lines, max_lines=max_lines, max_chars=max_chars)
    return ""


def check_file(
    ws_root: Path,
    target: Path,
    rel: str,
    text: str,
    *,
    timeout_s: float = 4.0,
    max_lines: int = 12,
    max_chars: int = 1800,
) -> str:
    """Run a fast post-edit syntax, lint, or type check and return formatted diagnostics, or ''."""
    try:
        suffix = Path(rel).suffix.lower()
        if suffix in (".py", ".pyi"):
            return _check_python(
                ws_root, target, rel, text, timeout_s=timeout_s, max_lines=max_lines, max_chars=max_chars
            )
        if suffix == ".json":
            try:
                json.loads(text)
                return ""
            except json.JSONDecodeError as exc:
                return f"\n⚠ diagnostics (json): {exc.msg} at line {exc.lineno}, column {exc.colno}"
        if suffix == ".toml":
            try:
                tomllib.loads(text)
                return ""
            except tomllib.TOMLDecodeError as exc:
                return f"\n⚠ diagnostics (toml): {exc}"
        if suffix in (".yaml", ".yml"):
            try:
                yaml.safe_load(text)
                return ""
            except yaml.YAMLError as exc:
                first = str(exc).splitlines()[0] if str(exc) else "invalid YAML"
                return f"\n⚠ diagnostics (yaml): {first}"
        if suffix in (".ts", ".tsx", ".mts", ".cts"):
            return _check_typescript(
                ws_root, target, timeout_s=timeout_s, max_lines=max_lines, max_chars=max_chars
            )
        if suffix in (".js", ".jsx", ".mjs", ".cjs"):
            return _check_javascript(
                ws_root, target, suffix, timeout_s=timeout_s, max_lines=max_lines, max_chars=max_chars
            )
        if suffix == ".rs":
            return _check_rust(
                ws_root, target, rel, timeout_s=timeout_s, max_lines=max_lines, max_chars=max_chars
            )
        if suffix == ".go":
            return _check_go(target, timeout_s=timeout_s, max_lines=max_lines, max_chars=max_chars)
        if suffix in (".sh", ".bash"):
            return _check_shell(ws_root, target, timeout_s=timeout_s, max_lines=max_lines, max_chars=max_chars)
        if suffix in (".c", ".h", ".cc", ".cpp", ".cxx", ".hpp"):
            return _check_cpp(ws_root, target, timeout_s=timeout_s, max_lines=max_lines, max_chars=max_chars)
    except Exception:
        return ""
    return ""
