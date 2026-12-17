"""Tests for 11/10 Dev Link enhancements (stateless/compact MCP, confine_files, ranged reads, forgiving edits, caching)."""

from __future__ import annotations

from pathlib import Path

from conftest import text
from mcp import Client
from mcp.server.mcpserver import MCPServer

from dev_link_mcp.config import Config
from dev_link_mcp.config.models import SandboxConfig, ServerConfig
from dev_link_mcp.runtime import Runtime
from dev_link_mcp.tools import register_groups


def test_server_config_defaults_stateless_and_json():
    cfg = ServerConfig()
    assert cfg.stateless_http is True
    assert cfg.json_response is True


def test_sandbox_confine_files_with_none_backend(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("nope")
    cfg = Config(workspace=ws, state_dir=tmp_path / "state", sandbox=SandboxConfig(backend="none", confine_files=True)).finalize()
    rt = Runtime.create(cfg)
    try:
        assert rt.workspace.confined is True
    finally:
        rt.audit.close()


async def test_compact_output_strips_untyped_dict_schema(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("hello")
    cfg = Config(workspace=ws, state_dir=tmp_path / "state", sandbox=SandboxConfig(backend="none")).finalize()
    cfg.tools.compact_output = True
    rt = Runtime.create(cfg)
    mcp = MCPServer("test-compact")
    try:
        await register_groups(mcp, rt)
        async with Client(mcp) as client:
            listed = {t.name: t for t in (await client.list_tools()).tools}
            res = await client.call_tool("file_info", {"path": "a.txt"})
        assert listed["file_info"].output_schema is None
        assert res.structured_content is None
        assert "a.txt" in text(res)
    finally:
        rt.audit.close()


async def test_ranged_read_many_files(connect, workspace):
    (workspace / "a.py").write_text("\n".join(f"line {i}" for i in range(1, 21)) + "\n")
    (workspace / "b.py").write_text("\n".join(f"row {i}" for i in range(1, 21)) + "\n")
    async with connect("files") as client:
        r = await client.call_tool("read_many_files", {"paths": ["a.py:3-5", "b.py:10-12"]})
    out = text(r)
    assert "line 3" in out and "line 5" in out and "line 6" not in out
    assert "row 10" in out and "row 12" in out and "row 9" not in out


async def test_edit_file_forgiving_multi_edit_compact_and_syntax_warn(connect, workspace):
    target = workspace / "mod.py"
    target.write_text("def greet():\n    x = 1   \n    return x\n")
    async with connect("files") as client:
        # Whitespace-tolerant fallback (trailing spaces omitted in old_string)
        r1 = await client.call_tool(
            "edit_file",
            {
                "path": "mod.py",
                "edits": [
                    {"old_string": "    x = 1\n    return x", "new_string": "    x = 2\n    return x"},
                ],
            },
        )
        assert not r1.is_error
        assert "edited mod.py: 1 replacement" in text(r1)
        assert "syntax warning" not in text(r1)

        # Syntax error warning on invalid Python
        r2 = await client.call_tool(
            "edit_file",
            {"path": "mod.py", "old_string": "    return x", "new_string": "    return ("},
        )
        assert not r2.is_error
        assert "syntax warning" in text(r2)

        # Closest-match hint on not found
        r4 = await client.call_tool(
            "edit_file",
            {"path": "mod.py", "old_string": "def greet():\n    x = 999", "new_string": "pass"},
        )
        assert r4.is_error
        assert "Closest match" in text(r4)


async def test_auto_diagnostics_catches_errors_and_stays_silent_when_clean(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = Config(workspace=ws, state_dir=tmp_path / "state", sandbox=SandboxConfig(backend="none")).finalize()
    cfg.tools.auto_diagnostics = True
    rt = Runtime.create(cfg)
    mcp = MCPServer("test-diag")
    try:
        await register_groups(mcp, rt)
        async with Client(mcp) as client:
            # JSON error on write_file
            r_json = await client.call_tool("write_file", {"path": "bad.json", "content": '{"a": }'})
            assert "⚠ diagnostics (json)" in text(r_json)

            # Clean JSON on edit_file
            r_json_ok = await client.call_tool(
                "edit_file", {"path": "bad.json", "old_string": '{"a": }', "new_string": '{"a": 1}'}
            )
            assert "⚠ diagnostics" not in text(r_json_ok)

            # TOML error
            r_toml = await client.call_tool("write_file", {"path": "bad.toml", "content": "[broken\nx = 1"})
            assert "⚠ diagnostics (toml)" in text(r_toml)

            # YAML error
            r_yaml = await client.call_tool("write_file", {"path": "bad.yaml", "content": "a: [1, 2\n"})
            assert "⚠ diagnostics (yaml)" in text(r_yaml)

            # Python syntax error
            r_py_syn = await client.call_tool("write_file", {"path": "syn.py", "content": "def f(:\n    pass\n"})
            assert "⚠ diagnostics (python)" in text(r_py_syn)

            # Python ruff F821 undefined name
            r_py_ruff = await client.call_tool(
                "write_file", {"path": "undef.py", "content": "def f():\n    return missing_var\n"}
            )
            assert "⚠ diagnostics (ruff)" in text(r_py_ruff)
            assert "F821" in text(r_py_ruff)

            # Clean Python stays silent
            r_py_ok = await client.call_tool(
                "edit_file",
                {"path": "undef.py", "old_string": "return missing_var", "new_string": "return 42"},
            )
            assert "⚠ diagnostics" not in text(r_py_ok)

            # Bash syntax error
            r_sh = await client.call_tool("write_file", {"path": "bad.sh", "content": "if true; then\necho hi\n"})
            assert "⚠ diagnostics (bash)" in text(r_sh)
    finally:
        rt.audit.close()


async def test_auto_diagnostics_disabled_by_default(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = Config(workspace=ws, state_dir=tmp_path / "state", sandbox=SandboxConfig(backend="none")).finalize()
    rt = Runtime.create(cfg)
    mcp = MCPServer("test-diag-off")
    try:
        await register_groups(mcp, rt)
        async with Client(mcp) as client:
            r_json = await client.call_tool("write_file", {"path": "bad.json", "content": '{"a": }'})
            assert "⚠ diagnostics" not in text(r_json)
    finally:
        rt.audit.close()


def test_diagnostics_fail_open_on_timeout_and_missing_binary(tmp_path: Path, monkeypatch):
    import subprocess

    from dev_link_mcp.tools import diagnostics

    target = tmp_path / "test.sh"
    target.write_text("echo hi\n")

    def boom(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="bash", timeout=0.1)

    monkeypatch.setattr(subprocess, "run", boom)
    assert diagnostics.check_file(tmp_path, target, "test.sh", "echo hi\n") == ""

    monkeypatch.setattr(diagnostics.shutil, "which", lambda _name: None)
    assert diagnostics.check_file(tmp_path, target, "test.sh", "if true; then\n") == ""


def test_build_instructions_browser_and_browser_act(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    from dev_link_mcp import app as app_mod

    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = Config(workspace=ws, state_dir=tmp_path / "state", sandbox=SandboxConfig(backend="none")).finalize()

    monkeypatch.setattr(app_mod.shutil, "which", lambda name: "/usr/bin/browser-act" if name == "browser-act" else None)
    text_off = app_mod.build_instructions(cfg, SimpleNamespace(tools={"files": [], "shell": []}), "none")
    assert "ask the user to enable --profile web" in text_off
    assert "browser-act --help" in text_off

    text_on = app_mod.build_instructions(cfg, SimpleNamespace(tools={"files": [], "shell": [], "browser": []}), "none")
    assert "programmatic/dev QA" in text_on
    assert "enable --profile web" not in text_on
    assert "browser-act --help" in text_on

    monkeypatch.setattr(app_mod.shutil, "which", lambda _name: None)
    text_no_cli = app_mod.build_instructions(cfg, SimpleNamespace(tools={"files": [], "shell": []}), "none")
    assert "browser-act" not in text_no_cli
