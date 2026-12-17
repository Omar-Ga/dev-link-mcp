"""Workspace and server information."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from dev_link_mcp.runtime import Runtime
from dev_link_mcp.tools.base import ToolGroup
from dev_link_mcp.tools.common import READ_ONLY

_TOOLCHAINS = {
    "python3": "python3 --version",
    "uv": "uv --version",
    "node": "node --version",
    "npm": "npm --version",
    "pnpm": "pnpm --version",
    "yarn": "yarn --version",
    "bun": "bun --version",
    "deno": "deno --version",
    "java": "java -version",
    "mvn": "mvn -v",
    "gradle": "gradle --version",
    "go": "go version",
    "cargo": "cargo --version",
    "rustc": "rustc --version",
    "gcc": "gcc --version",
    "make": "make --version",
    "cmake": "cmake --version",
    "git": "git --version",
    "rg": "rg --version",
    "dotnet": "dotnet --version",
    "php": "php --version",
    "ruby": "ruby --version",
}

_SKIP_DIRS = frozenset(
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
        ".dev-link",
        "dist",
        "build",
        "target",
        ".next",
        ".nuxt",
        ".cache",
    }
)


def _git_summary(root: Path) -> list[str]:
    if not (root / ".git").exists():
        return []
    out: list[str] = []
    try:
        branch = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        log = subprocess.run(
            ["git", "-C", str(root), "log", "-n", "3", "--oneline"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        b_name = branch.stdout.strip() if branch.returncode == 0 else "?"
        dirty = len([ln for ln in status.stdout.splitlines() if ln.strip()]) if status.returncode == 0 else 0
        out.append(f"git: branch={b_name}, dirty={dirty}")
        if log.returncode == 0 and log.stdout.strip():
            for ln in log.stdout.strip().splitlines():
                out.append(f"  {ln}")
    except Exception:
        pass
    return out


def _depth2_tree(root: Path, max_entries: int = 35) -> list[str]:
    lines: list[str] = []
    try:
        top = sorted(os.scandir(root), key=lambda e: (not e.is_dir(), e.name.lower()))
    except OSError:
        return lines
    count = 0
    for entry in top:
        if count >= max_entries:
            lines.append("  ... (more entries)")
            break
        if entry.name in _SKIP_DIRS:
            continue
        count += 1
        if entry.is_dir(follow_symlinks=False):
            lines.append(f"  {entry.name}/")
            try:
                children = sorted(os.scandir(entry.path), key=lambda e: (not e.is_dir(), e.name.lower()))
            except OSError:
                continue
            shown_sub = 0
            for sub in children:
                if sub.name in _SKIP_DIRS:
                    continue
                if count >= max_entries or shown_sub >= 8:
                    lines.append("    ...")
                    break
                count += 1
                shown_sub += 1
                suffix = "/" if sub.is_dir(follow_symlinks=False) else ""
                lines.append(f"    {sub.name}{suffix}")
        else:
            lines.append(f"  {entry.name}")
    return lines


def _register(mcp: MCPServer, rt: Runtime) -> None:
    cached_toolchains: str | None = None

    @mcp.tool(annotations=READ_ONLY)
    async def workspace_info() -> str:
        """Describe the environment: workspace root, git status, project structure, sandbox/limits,
        and installed toolchains (cached). Call this first in a new session."""
        nonlocal cached_toolchains
        cfg = rt.config

        if cached_toolchains is None:
            probe = "; ".join(
                f'command -v {name} >/dev/null && echo "{name}: $({cmd} 2>&1 | grep -v "^\\s*$" | head -1)"'
                for name, cmd in _TOOLCHAINS.items()
            )
            result = await rt.sandbox.run(rt.sandbox.shell_argv(probe), timeout_s=60)
            cached_toolchains = result.stdout.strip() or "(none detected)"

        git_lines, tree_lines = await asyncio.gather(
            asyncio.to_thread(_git_summary, rt.workspace.root),
            asyncio.to_thread(_depth2_tree, rt.workspace.root),
        )

        if rt.sandbox.enabled:
            network = "allowed" if cfg.sandbox.network else "blocked"
            mode = [
                f"sandbox: {rt.sandbox.backend.name}; network {network}; files confined to workspace",
            ]
        else:
            file_note = "files confined to workspace" if cfg.sandbox.confine_files else "files unconfined"
            mode = [
                f"sandbox: {rt.sandbox.backend.name} (OFF, full local access) - {file_note}",
            ]

        procs = rt.processes.list()
        running_procs = [p["id"] for p in procs if p.get("running")]

        lines = [
            f"workspace: {rt.workspace.root}",
            *mode,
            f"limits: timeout={cfg.limits.default_timeout_s:.0f}s (max {cfg.limits.max_timeout_s:.0f}s), "
            f"output_cap={cfg.limits.max_output_bytes}B"
            + (f", mem={cfg.limits.memory_mb}MiB" if cfg.limits.memory_mb is not None else "")
            + (f", pids={cfg.limits.max_pids}" if cfg.limits.max_pids is not None else ""),
            *(
                [f"active_processes: {', '.join(running_procs)}"]
                if running_procs
                else []
            ),
            *(
                [
                    "unavailable_groups: "
                    + ", ".join(f"{name} ({hint})" for name, hint in rt.unavailable_groups.items())
                ]
                if rt.unavailable_groups
                else []
            ),
            *(git_lines if git_lines else []),
            *(["structure:", *tree_lines] if tree_lines else []),
            "toolchains:",
            cached_toolchains,
        ]
        return "\n".join(lines)

    @mcp.tool(annotations=READ_ONLY)
    async def server_status() -> dict[str, Any]:
        """Server health: background processes, tool calls and errors in the last 24 hours, and
        free disk space on the workspace volume."""
        stats = await asyncio.to_thread(rt.audit.stats)
        disk = shutil.disk_usage(rt.workspace.root)
        return {
            "processes": [{**p, "cwd": rt.workspace.rel(Path(p["cwd"]))} for p in rt.processes.list()],
            "calls_24h": stats["calls"],
            "errors_24h": stats["errors"],
            "disk_free_gb": round(disk.free / 1e9, 2),
        }


class SystemGroup(ToolGroup):
    """Workspace and server information."""

    name = "system"

    def register(self, mcp: MCPServer) -> None:
        _register(mcp, self.rt)
