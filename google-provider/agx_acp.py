#!/usr/bin/env python3
"""Per-account AGX Gemini Web ACP bridge for T3 Code with built-in browser sign-in."""

from __future__ import annotations

import argparse
import base64
import fcntl
import fnmatch
import hashlib
import html as html_mod
import http.client
import importlib.util
import json
import mimetypes
import os
import re
import shutil
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


ROOT_DIR = Path(__file__).resolve().parent.parent
_OPT_AGX_CLI = Path.home() / ".local" / "opt" / "agx" / "src" / "agx_cli.py"
AGX_CLI = _OPT_AGX_CLI if _OPT_AGX_CLI.is_file() else (ROOT_DIR / "src" / "agx_cli.py")
ACCOUNTS_FILE = Path(__file__).with_name("accounts.json")
SESSION_DIR = Path.home() / ".t3/userdata/providers/agx-acp/sessions"
RUNTIME_STATE_FILE = SESSION_DIR.parent / "runtime_state.json"
PACING_LOCK_FILE = SESSION_DIR.parent / ".pacing.lock"
OUTPUT_LOCK = threading.Lock()

MIN_REQUEST_SPACING_SEC = 3.0
LONG_RUN_REQUEST_SPACING_SEC = 5.0
RETRY_REQUEST_SPACING_SEC = 6.0
MAX_REQUESTS_PER_MINUTE = 8
MODEL_TIER_COOLDOWN_SEC = 300.0
IP_GATE_COOLDOWN_SEC = 120.0
# The gateway can wait 148 seconds before emitting response headers or its final error.
GATEWAY_RESPONSE_HEADER_TIMEOUT_SEC = 155.0

AUTH_METHOD_BROWSER = "google-browser-signin"
AUTH_METHOD_FRESH = "google-browser-fresh"

LOGIN_URL_CHOOSER = "https://accounts.google.com/AccountChooser?continue=https%3A%2F%2Fgemini.google.com%2Fapp"
LOGIN_URL_FRESH = "https://accounts.google.com/ServiceLogin?continue=https%3A%2F%2Fgemini.google.com%2Fapp"
LOGIN_TIMEOUT_SECONDS = 285.0

GOOGLE_COOKIE_WHITELIST: tuple[str, ...] = (
    "__Secure-1PSID",
    "__Secure-3PSID",
    "__Secure-1PSIDTS",
    "__Secure-3PSIDTS",
    "__Secure-1PSIDRTS",
    "__Secure-3PSIDRTS",
    "__Secure-1PSIDCC",
    "__Secure-3PSIDCC",
    "__Secure-1PAPISID",
    "__Secure-3PAPISID",
    "SAPISID",
    "APISID",
    "SSID",
    "HSID",
    "SID",
    "SIDCC",
    "OSID",
    "__Secure-OSID",
    "NID",
    # Set after solving google.com/sorry; without it a flagged network gets only verification pages.
    "GOOGLE_ABUSE_EXEMPTION",
    "AEC",
    "SEARCH_SAMESITE",
)
GOOGLE_COOKIE_WHITELIST_SET = frozenset(GOOGLE_COOKIE_WHITELIST)
ALLOWED_GOOGLE_HOSTS = frozenset({
    ".google.com",
    "google.com",
    "gemini.google.com",
    ".gemini.google.com",
})

FALLBACK_MODELS: tuple[tuple[str, str], ...] = (
    ("gemini-4-carbon", "Gemini 4 Carbon"),
    ("gemini-4-neon", "Gemini 4 Neon"),
    ("gemini-4-hydrogen", "Gemini 4 Hydrogen"),
    ("gemini-auto", "Gemini Auto"),
)

# Per-model real Gemini Thinking Level options (aligned with Gemini 4 & BG3 THINKING_LEVEL enum).
MODEL_THOUGHT_LEVELS: dict[str, tuple[str, tuple[tuple[str, str], ...]]] = {
    # Gemini Web offers Helium and Neon exactly these levels (otAQ7b model policy): Low / Medium / High.
    "gemini-4-neon": (
        "low",
        (
            ("low", "Low"),
            ("medium", "Medium"),
            ("high", "High"),
        ),
    ),
    "gemini-4-hydrogen": (
        "high",
        (
            ("low", "Low"),
            ("medium", "Medium"),
            ("high", "High"),
        ),
    ),
    "gemini-4-carbon": (
        "high",
        (
            ("low", "Low"),
            ("medium", "Medium"),
            ("high", "High"),
            ("max", "Deep Think"),
        ),
    ),
    "gemini-auto": (
        "auto",
        (
            ("auto", "Auto"),
            ("low", "Low"),
            ("medium", "Medium"),
            ("high", "High"),
        ),
    ),
}

DEFAULT_THOUGHT_LEVELS: tuple[str, tuple[tuple[str, str], ...]] = (
    "high",
    (
        ("low", "Low"),
        ("medium", "Medium"),
        ("high", "High"),
        ("xhigh", "Extra"),
    ),
)


def thought_levels_for_model(model: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    return MODEL_THOUGHT_LEVELS.get(model, DEFAULT_THOUGHT_LEVELS)

_ACTIVE_LOGIN_PROCS: set[subprocess.Popen[Any]] = set()
_ACTIVE_LOGIN_LOCK = threading.Lock()
_SILENT_REFRESH_COOLDOWN_SECONDS = 60.0


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


class LocalCooldownError(RpcError):
    """Raised locally by _wait_for_ip_pacing when an IP cooldown is still active (never re-extends cooldown)."""


@dataclass
class Turn:
    connection: http.client.HTTPConnection
    cancelled: threading.Event = field(default_factory=threading.Event)
    stream_socket: socket.socket | None = None
    active_proc: subprocess.Popen[Any] | None = None
    hold_reply: bool = False
    flushed_in_attempt: bool = False
    last_tool_parse_errors: list[dict[str, Any]] = field(default_factory=list)

    def cancel(self) -> None:
        self.cancelled.set()
        proc = self.active_proc
        if proc is not None and proc.poll() is None:
            terminate_process(proc)
        active_socket = self.stream_socket or self.connection.sock
        if active_socket is not None:
            try:
                active_socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def _with_runtime_state(mutator: Callable[[dict[str, Any]], Any]) -> Any:
    """Atomically read, mutate, and persist shared cross-process AGX runtime state under an exclusive flock."""
    state_path = RUNTIME_STATE_FILE
    lock_path = PACING_LOCK_FILE
    state_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd_lock = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(fd_lock, "a+", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            state: dict[str, Any] = {}
            if state_path.is_file():
                try:
                    loaded = json.loads(state_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        state = loaded
                except Exception:  # noqa: BLE001
                    state = {}
            result = mutator(state)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=state_path.parent,
                prefix=".runtime_state_",
                suffix=".tmp",
                delete=False,
            ) as tmp_f:
                json.dump(state, tmp_f, ensure_ascii=False, indent=2)
                tmp_name = tmp_f.name
            os.chmod(tmp_name, 0o600)
            os.replace(tmp_name, state_path)
            return result
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def _get_model_cooldown_remaining(model: str) -> float:
    if not model:
        return 0.0

    def _read(state: dict[str, Any]) -> float:
        cooldowns = state.get("model_cooldowns")
        if not isinstance(cooldowns, dict):
            return 0.0
        until = float(cooldowns.get(model) or 0.0)
        rem = until - time.time()
        if rem <= 0.0:
            cooldowns.pop(model, None)
            return 0.0
        return rem

    return float(_with_runtime_state(_read) or 0.0)


def _record_model_tier_failure(model: str, slot: int | str) -> bool:
    """Record a failure for `model` on `slot`; trip a 5-min tier cooldown if >=2 distinct slots fail within 90s."""
    if not model or model == "gemini-4-hydrogen":
        return False

    def _update(state: dict[str, Any]) -> bool:
        now = time.time()
        rec_map = state.setdefault("model_recent_failures", {})
        if not isinstance(rec_map, dict):
            rec_map = {}
            state["model_recent_failures"] = rec_map
        raw_list = rec_map.get(model) or []
        recent = [
            e
            for e in raw_list
            if isinstance(e, dict) and (now - float(e.get("ts") or 0.0)) <= 90.0
        ]
        recent.append({"slot": str(slot), "ts": now})
        distinct_slots = {str(e.get("slot") or "") for e in recent}
        if len(distinct_slots) >= 2:
            cooldowns = state.setdefault("model_cooldowns", {})
            if not isinstance(cooldowns, dict):
                cooldowns = {}
                state["model_cooldowns"] = cooldowns
            cooldowns[model] = now + MODEL_TIER_COOLDOWN_SEC
            rec_map.pop(model, None)
            return True
        rec_map[model] = recent[-10:]
        return False

    return bool(_with_runtime_state(_update))


def _clear_model_tier_failure(model: str) -> None:
    if not model:
        return

    def _clear(state: dict[str, Any]) -> None:
        rec_map = state.get("model_recent_failures")
        if isinstance(rec_map, dict):
            rec_map.pop(model, None)
        cooldowns = state.get("model_cooldowns")
        if isinstance(cooldowns, dict):
            cooldowns.pop(model, None)

    _with_runtime_state(_clear)


def _record_ip_verification_gate(label: str) -> None:
    def _record(state: dict[str, Any]) -> None:
        state["ip_cooldown_until"] = time.time() + IP_GATE_COOLDOWN_SEC
        state["ip_cooldown_label"] = label

    _with_runtime_state(_record)


def _clear_ip_verification_gate() -> None:
    def _clear(state: dict[str, Any]) -> None:
        state.pop("ip_cooldown_until", None)
        state.pop("ip_cooldown_label", None)

    _with_runtime_state(_clear)


def _clear_all_cooldowns() -> None:
    def _clear(state: dict[str, Any]) -> None:
        state.pop("ip_cooldown_until", None)
        state.pop("ip_cooldown_label", None)
        state.pop("model_cooldowns", None)
        state.pop("model_failures", None)

    _with_runtime_state(_clear)


def _get_ip_gate_cooldown_remaining() -> tuple[float, str]:
    def _read(state: dict[str, Any]) -> tuple[float, str]:
        until = float(state.get("ip_cooldown_until") or 0.0)
        rem = until - time.time()
        lbl = str(state.get("ip_cooldown_label") or "")
        if rem <= 0.0:
            state.pop("ip_cooldown_until", None)
            state.pop("ip_cooldown_label", None)
            return 0.0, ""
        return rem, lbl

    return _with_runtime_state(_read)


def _wait_for_ip_pacing(turn: Turn, *, step: int = 0, is_retry: bool = False) -> None:
    """Enforce polite cross-process pacing and abort immediately if an active Google verification cooldown is in effect."""
    min_gap = (
        RETRY_REQUEST_SPACING_SEC
        if is_retry
        else (LONG_RUN_REQUEST_SPACING_SEC if step > 6 else MIN_REQUEST_SPACING_SEC)
    )

    def _reserve(state: dict[str, Any]) -> tuple[bool, float, str]:
        now = time.time()
        until = float(state.get("ip_cooldown_until") or 0.0)
        ip_rem = until - now
        if ip_rem > 0.0:
            return True, ip_rem, str(state.get("ip_cooldown_label") or "")
        state.pop("ip_cooldown_until", None)
        state.pop("ip_cooldown_label", None)
        last_req_ts = float(state.get("last_request_ts") or 0.0)
        if last_req_ts > now + 300.0:
            last_req_ts = 0.0
        scheduled = max(now, last_req_ts + min_gap)
        raw_recent = state.get("recent_request_ts")
        if not isinstance(raw_recent, list):
            raw_recent = []
        recent = sorted(
            float(t)
            for t in raw_recent
            if isinstance(t, (int, float)) and (now - 60.0) < float(t) <= (now + 300.0)
        )
        if len(recent) >= MAX_REQUESTS_PER_MINUTE:
            window_ready = recent[-MAX_REQUESTS_PER_MINUTE] + 60.5
            scheduled = max(scheduled, window_ready)
        recent.append(scheduled)
        state["recent_request_ts"] = recent[-32:]
        state["last_request_ts"] = scheduled
        return False, max(0.0, scheduled - now), ""

    blocked, wait_sec, label = _with_runtime_state(_reserve)
    if blocked:
        rem_sec = max(1, int(wait_sec + 0.999))
        raise LocalCooldownError(
            -32603,
            f"إيقاف محلي مؤقت ({rem_sec} ثانية متبقية) لتفادي تمديد حظر Google على الـ IP (آخر رصد على {label or 'الحساب'}). "
            "هذا الحظر على مستوى الشبكة/الـ IP لطلبات الـ POST (وليس بسبب تسجيل الدخول، لذلك فتح gemini.google.com بدون كابتشا لا يرفعه). "
            "إذا غيّرت الشبكة/الـ IP (إعادة تشغيل الراوتر أو هوت سبوت) اكتب `/reset-cooldown` لتجربة الإرسال فورًا، أو انتظر انتهاء العدّاد.",
        )
    if wait_sec > 0.0:
        deadline = time.monotonic() + wait_sec
        while True:
            if turn.cancelled.is_set():
                return
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            time.sleep(min(0.2, rem))


def send(**message: Any) -> None:
    with OUTPUT_LOCK:
        print(json.dumps({"jsonrpc": "2.0", **message}, ensure_ascii=False), flush=True)


def update(session_id: str, kind: str, text: str) -> None:
    send(
        method="session/update",
        params={
            "sessionId": session_id,
            "update": {"sessionUpdate": kind, "content": {"type": "text", "text": text}},
        },
    )


def emit_tool_call(
    session_id: str,
    tool_call_id: str,
    title: str,
    kind: str,
    raw_input: dict[str, Any],
    locations: list[dict[str, Any]] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "sessionUpdate": "tool_call",
        "toolCallId": tool_call_id,
        "title": title,
        "kind": kind,
        "status": "in_progress",
        "rawInput": raw_input,
    }
    if locations:
        payload["locations"] = locations
    send(method="session/update", params={"sessionId": session_id, "update": payload})


def emit_tool_call_update(
    session_id: str,
    tool_call_id: str,
    status: str,
    text_output: str,
    raw_output: Any = None,
) -> None:
    payload: dict[str, Any] = {
        "sessionUpdate": "tool_call_update",
        "toolCallId": tool_call_id,
        "status": status,
        "content": [{"type": "content", "content": {"type": "text", "text": text_output[:16000]}}],
    }
    if raw_output is not None:
        payload["rawOutput"] = raw_output
    send(method="session/update", params={"sessionId": session_id, "update": payload})


def emit_plan_update(session_id: str, steps: list[dict[str, Any]]) -> None:
    entries: list[dict[str, Any]] = []
    status_map = {
        "pending": "pending",
        "in_progress": "in_progress",
        "done": "completed",
        "completed": "completed",
        "skipped": "completed",
        "failed": "completed",
    }
    for item in steps[:16]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or item.get("content") or "").strip()
        if not title:
            continue
        raw_st = str(item.get("status") or "pending").strip().lower()
        entries.append(
            {
                "content": title,
                "priority": str(item.get("priority") or "medium"),
                "status": status_map.get(raw_st, "pending"),
            }
        )
    if entries:
        send(
            method="session/update",
            params={"sessionId": session_id, "update": {"sessionUpdate": "plan", "entries": entries}},
        )


MAX_AGENT_STEPS = 120
MAX_AUTO_CONTINUATIONS = 12
MAX_TOOL_RESULT_CHARS = 16000
MEDIA_VENV_PYTHON = Path.home() / ".local" / "opt" / "agx" / "media-venv" / "bin" / "python"
_GFLOW_MCP_MODULE: Any = None
_GFLOW_MCP_MTIME: float = 0.0
_GFLOW_MCP_PATH: Path | None = None
_GFLOW_MCP_LOCK = threading.Lock()
_BG_TASKS: dict[str, dict[str, Any]] = {}
_BG_TASKS_LOCK = threading.Lock()
_BG_TASK_SEQ = 0
_SKILLS_CACHE: tuple[float, list[dict[str, str]]] = (0.0, [])
_PLUGINS_INDEX_CACHE: tuple[float, dict[str, Any]] = (0.0, {})
_T3_TOOLS_CACHE: tuple[float, list[str]] = (0.0, [])


def _load_gflow_mcp_module() -> Any:
    global _GFLOW_MCP_MODULE, _GFLOW_MCP_MTIME, _GFLOW_MCP_PATH
    with _GFLOW_MCP_LOCK:
        for candidate in (
            Path(__file__).resolve().parent / "gflow_mcp_server.py",
            Path.home() / ".t3" / "plugins" / "local" / "google-flow" / "scripts" / "gflow_mcp_server.py",
        ):
            if candidate.is_file():
                try:
                    mtime = candidate.stat().st_mtime
                except OSError:
                    mtime = 0.0
                if _GFLOW_MCP_MODULE is not None and _GFLOW_MCP_PATH == candidate and mtime == _GFLOW_MCP_MTIME:
                    return _GFLOW_MCP_MODULE
                spec = importlib.util.spec_from_file_location("gflow_mcp_server_bridge", str(candidate))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    _GFLOW_MCP_MODULE = mod
                    _GFLOW_MCP_MTIME = mtime
                    _GFLOW_MCP_PATH = candidate
                    return mod
    return None


def _agent_tool_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("GFLOW_CLI_TELEMETRY", "0")
    env.setdefault("GFLOW_CLI_BROWSER_VISIBILITY", "headless")
    if len(env.get("TMPDIR", "")) > 40 and os.path.isdir("/tmp"):
        env["TMPDIR"] = "/tmp"
    path_parts = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
    for extra_bin in (str(Path.home() / ".t3" / "bin"), str(Path.home() / ".local" / "bin")):
        if os.path.isdir(extra_bin) and extra_bin not in path_parts:
            path_parts.insert(0, extra_bin)
    env["PATH"] = os.pathsep.join(path_parts)
    return env


def _resolve_tool_path(raw_path: str, cwd: str) -> Path:
    expanded = os.path.expanduser((raw_path or "").strip())
    p = Path(expanded)
    if not p.is_absolute():
        p = Path(cwd) / p
    return p.resolve()


def verify_local_plugin(name: str) -> dict[str, Any]:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("Expected the local plugin directory name.")
    root = Path.home() / ".t3/plugins/local" / name
    manifest_main = root / "plugin.json"
    manifest_codex = root / ".codex-plugin/plugin.json"
    manifest = manifest_main if manifest_main.is_file() else manifest_codex
    if not manifest.is_file():
        raise ValueError(f"Missing plugin manifest in {root} (expected plugin.json or .codex-plugin/plugin.json)")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("name") != name:
        raise ValueError("The manifest name must match the plugin directory.")
    skills = sorted((root / "skills").glob("*/SKILL.md"))
    for skill in skills:
        if not skill.read_text(encoding="utf-8").strip():
            raise ValueError(f"Empty skill: {skill}")
    servers: dict[str, Any] = {}
    mcp = root / ".mcp.json"
    inline_mcp = data.get("mcpServers")
    if mcp.is_file():
        config = json.loads(mcp.read_text(encoding="utf-8"))
        servers = config.get("mcpServers", config)
    elif isinstance(inline_mcp, dict):
        servers = inline_mcp
    elif isinstance(inline_mcp, str) and inline_mcp.strip():
        mcp_target = (root / inline_mcp.strip()).resolve()
        if not mcp_target.is_file():
            raise ValueError(f"Missing MCP config file: {mcp_target}")
        config = json.loads(mcp_target.read_text(encoding="utf-8"))
        servers = config.get("mcpServers", config)
    if servers:
        if not isinstance(servers, dict):
            raise ValueError("Invalid mcpServers format; expected object.")
        servers = _expand_plugin_vars(servers, root)
        for key, entry in servers.items():
            if not isinstance(entry, dict) or not (entry.get("command") or entry.get("url")):
                raise ValueError(f"Missing command or URL for {key}")
            if entry.get("command") and not entry.get("url"):
                cmd_raw = os.path.expanduser(str(entry["command"]).strip())
                if "/" in cmd_raw:
                    cmd_path = Path(cmd_raw)
                    if not cmd_path.is_absolute():
                        cmd_path = (root / cmd_path).resolve()
                    if not cmd_path.is_file():
                        raise ValueError(f"MCP command not found for {key}: {cmd_path}")
                    if not os.access(cmd_path, os.X_OK):
                        raise ValueError(f"MCP command is not executable for {key}: {cmd_path} (run chmod +x)")
                elif not shutil.which(cmd_raw):
                    raise ValueError(f"MCP command '{cmd_raw}' not found in PATH for {key}")
    if not skills and not servers:
        raise ValueError("Add a skill or an MCP server to this plugin.")
    state_file = Path.home() / ".t3/userdata/plugins-state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    mcp_state = state.get("mcpEnabledById") if isinstance(state.get("mcpEnabledById"), dict) else {}
    mcp_enabled = {srv: mcp_state.get(f"app:{srv}") for srv in sorted(servers)}
    result: dict[str, Any] = {
        "ok": True,
        "manifest": str(manifest),
        "skills": [str(path) for path in skills],
        "servers": sorted(servers),
        "enabled": (state.get("enabledById") or {}).get(name),
        "mcp_enabled": mcp_enabled,
        "verified": "local files only; check MCP connectivity with mcp_list_tools",
    }
    if manifest_codex.is_file():
        result["codex_manifest"] = str(manifest_codex)
    return result


AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "verify_t3_plugin",
            "description": "Check a local T3 plugin on this machine after installation or repair.",
            "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run bash command on Linux (git, python3, node, pnpm, ffmpeg, yt-dlp, curl, gflow, t3, builds, tests). Use background=true for servers/long jobs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "cwd": {"type": "string"},
                    "timeout_sec": {"type": "integer", "description": "Default 180, max 600."},
                    "background": {"type": "boolean"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_task",
            "description": "Manage background shell tasks: list, status (with optional wait_sec), send_input (append '\\n'), or kill.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "status", "send_input", "kill"]},
                    "task_id": {"type": "string"},
                    "input": {"type": "string"},
                    "wait_sec": {"type": "number", "description": "0-30s wait before reading logs."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read text file with line numbers or media file metadata.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file (auto-creates parent dirs). Supports append=true for chunking large files and executable=true for scripts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "append": {"type": "boolean", "description": "Append to file instead of overwriting (useful for chunking large files)."},
                    "executable": {"type": "boolean", "description": "Set executable permission (chmod +x) after writing."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace exact text block(s): single {target, replacement} or atomic batch `edits`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"target": {"type": "string"}, "replacement": {"type": "string"}},
                            "required": ["target", "replacement"],
                        },
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Delete a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob_files",
            "description": "Find files matching glob pattern (e.g. '**/*.ts').",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files/dirs (ignoring .git, node_modules, dist, __pycache__).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "max_depth": {"type": "integer", "description": "1-4, default 2."}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Regex/literal ripgrep search across files.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}, "glob": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "flow_accounts_status",
            "description": "List all 8 Google Flow accounts, sign-in status, consent flags, and live credits (0 cost).",
            "parameters": {
                "type": "object",
                "properties": {"include_credits": {"type": "boolean"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "flow_generate_image",
            "description": "Generate/edit images on Google Flow (nano3 default/14 refs, nano2.1, nano-pro, imagen4; 2k/4k upscale; multi-account pool).",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "model": {"type": "string", "description": "nano3|nano2.1|nano-pro|nano2-lite|imagen4"},
                    "aspect": {"type": "string", "description": "16:9|9:16|1:1|4:3|3:4|4:5|..."},
                    "count": {"type": "integer"},
                    "upscale": {"type": "string", "description": "1k|2k|4k"},
                    "thinking_level": {"type": "string", "description": "low|medium|high"},
                    "refs": {"type": "array", "items": {"type": "string"}},
                    "out_dir": {"type": "string"},
                    "out_file": {"type": "string"},
                    "project": {"type": "string"},
                    "profile": {"type": "string", "description": "Profile name or 'auto'."},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "flow_generate_video",
            "description": "Generate video on Google Flow (omni-1.2-flash default 3-15s/audio/7 refs, or veo-lite; t2v/i2v/r2v; 1080p/4k upscale).",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "model": {"type": "string", "description": "omni-1.2-flash|veo-lite|veo-lite-lp"},
                    "aspect": {"type": "string", "description": "16:9|9:16"},
                    "duration": {"type": "integer"},
                    "resolution": {"type": "string", "description": "720p|360p"},
                    "upscale": {"type": "string", "description": "none|1080p|4k|720p|270p"},
                    "initial_frame": {"type": "string"},
                    "end_frame": {"type": "string"},
                    "refs": {"type": "array", "items": {"type": "string"}},
                    "count": {"type": "integer"},
                    "out_dir": {"type": "string"},
                    "out_file": {"type": "string"},
                    "project": {"type": "string"},
                    "profile": {"type": "string"},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "flow_edit_or_extend_video",
            "description": "Edit local .mp4 / Flow UUID (action='edit', up to 5 refs) or extend Flow clip (action='extend', up to 3 refs).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["edit", "extend"]},
                    "target": {"type": "string"},
                    "prompt": {"type": "string"},
                    "refs": {"type": "array", "items": {"type": "string"}},
                    "model": {"type": "string", "description": "omni-1.2-flash|omni-1.2|omni-flash"},
                    "aspect": {"type": "string"},
                    "resolution": {"type": "string", "description": "720p|360p"},
                    "duration": {"type": "integer"},
                    "project": {"type": "string"},
                    "out_file": {"type": "string"},
                    "out_dir": {"type": "string"},
                    "profile": {"type": "string"},
                },
                "required": ["action", "target", "prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "flow_upscale",
            "description": "Upscale Flow image (2k|4k) or video (1080p|4k|720p|270p).",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["image", "video"]},
                    "media_id": {"type": "string"},
                    "scale": {"type": "string"},
                    "project": {"type": "string"},
                    "out_dir": {"type": "string"},
                    "profile": {"type": "string"},
                },
                "required": ["kind", "media_id", "scale"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "flow_local_video",
            "description": "Local ffmpeg editing (0 credits): extract_frames, trim, concat, add_audio, captions, speed, resize.",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {"type": "string", "enum": ["extract_frames", "trim", "concat", "add_audio", "captions", "speed", "resize"]},
                    "input_path": {"type": "string"},
                    "inputs": {"type": "array", "items": {"type": "string"}},
                    "output_path": {"type": "string"},
                    "out_dir": {"type": "string"},
                    "num_frames": {"type": "integer"},
                    "start_sec": {"type": "number"},
                    "end_sec": {"type": "number"},
                    "crossfade_sec": {"type": "number"},
                    "audio_path": {"type": "string"},
                    "audio_volume": {"type": "number"},
                    "replace_audio": {"type": "boolean"},
                    "srt_path": {"type": "string"},
                    "speed_factor": {"type": "number"},
                    "width": {"type": "integer"},
                    "height": {"type": "integer"},
                },
                "required": ["operation"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "flow_tool",
            "description": "Invoke extra Google Flow tools: flow_models, flow_image_layers, flow_image_svg, flow_character_manage, flow_voice_tts, flow_data_list, flow_run_cli.",
            "parameters": {
                "type": "object",
                "properties": {"tool_name": {"type": "string"}, "arguments": {"type": "object"}},
                "required": ["tool_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_drive_file",
            "description": "Probe (probe_only=true) or download Google Drive file by file_id/URL (resumable, multi-GB, cookie fallback).",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_id": {"type": "string"},
                    "output_path": {"type": "string"},
                    "probe_only": {"type": "boolean"},
                    "timeout_sec": {"type": "integer"},
                },
                "required": ["file_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_media",
            "description": "SEE images/video frames/PDFs or HEAR audio via native multimodal vision/hearing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "question": {"type": "string"},
                    "mode": {"type": "string", "description": "For video: visual|audio|video"},
                    "num_frames": {"type": "integer"},
                    "start_sec": {"type": "number"},
                    "duration_sec": {"type": "number"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "transcribe_audio",
            "description": "Transcribe audio/video (Arabic/English) with timestamps + ffmpeg silence intervals.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "language": {"type": "string"},
                    "model_size": {"type": "string", "description": "base|small|medium"},
                    "noise_db": {"type": "number"},
                    "min_silence": {"type": "number"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the public web for docs, APIs, errors, or facts.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch HTTP/HTTPS URL as clean readable text.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}, "max_chars": {"type": "integer"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_plan",
            "description": "Update live task checklist in T3 Code UI (3-10 steps).",
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "status": {"type": "string", "enum": ["pending", "in_progress", "done", "skipped", "failed"]},
                            },
                            "required": ["title", "status"],
                        },
                    },
                },
                "required": ["steps"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_list_tools",
            "description": "List available MCP servers or inspect tool schemas on one server.",
            "parameters": {
                "type": "object",
                "properties": {"server": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_call_tool",
            "description": "Call any tool on any MCP server (gflow-direct, t3-browser-use, colab-cli, t3-code, plugins).",
            "parameters": {
                "type": "object",
                "properties": {
                    "server": {"type": "string"},
                    "tool_name": {"type": "string"},
                    "arguments": {"type": "object"},
                },
                "required": ["server", "tool_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "switch_account",
            "description": "Switch Gemini LLM account (1-8: bokl393,safeone,md2077,md2099,md2088,mego,md393,okaaborg) and/or Google Flow profile ('auto' or '<name>,auto') mid-chat.",
            "parameters": {
                "type": "object",
                "properties": {"gemini_account": {"type": "string"}, "flow_profile": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "t3_code_tool",
            "description": "Call any of T3 Code's 91 native host tools (preview_*, device_*, html_preview/html_render, delegate_task, t3_thread_*, t3_project_*, schedule_task, request_secret, PRs/issues). Use tool_name='list' + optional filter to search.",
            "parameters": {
                "type": "object",
                "properties": {"tool_name": {"type": "string"}, "arguments": {"type": "object"}, "filter": {"type": "string"}},
                "required": ["tool_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_plugins_skills",
            "description": "Search all 127+ installed T3 Code plugins & 460+ SKILL.md files (Paradev, Superset, Android, Browser Use, Flow, Colab, Playwright, etc.).",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "invoke_subagent",
            "description": "Run an autonomous subagent in a clean context window (optionally on another Google account) and return its verified report.",
            "parameters": {
                "type": "object",
                "properties": {
                    "role": {"type": "string"},
                    "prompt": {"type": "string"},
                    "readonly": {"type": "boolean"},
                    "account": {"type": "string"},
                    "max_steps": {"type": "integer"},
                },
                "required": ["role", "prompt"],
            },
        },
    },
]


_DRIVE_URL_RE = re.compile(
    r"https?://drive\.google\.com/(?:file/d/([A-Za-z0-9_-]{15,})[^\s]*|open\?[^\s]*\bid=([A-Za-z0-9_-]{15,})[^\s]*|uc\?[^\s]*\bid=([A-Za-z0-9_-]{15,})[^\s]*)"
)

_CANNED_GEMINI_ERRORS = (
    "i encountered an error doing what you asked",
    "i seem to be encountering an error",
    "i'm having a hard time fulfilling your request",
    "something went wrong",
    "there was a problem generating a response",
)


def is_gemini_canned_error(text: str) -> bool:
    low = (text or "").strip().lower()
    if not low or len(low) > 220:
        return False
    return any(sig in low for sig in _CANNED_GEMINI_ERRORS)


def is_broken_or_truncated_reply(text: str, use_tools: bool = False) -> bool:
    """Detect canned Gemini Web errors or truncated tool-call JSON fragments (e.g. `{"`) that should trigger automatic retry."""
    if is_gemini_canned_error(text):
        return True
    if not use_tools:
        return False
    stripped = (text or "").strip()
    if not stripped:
        return True
    # Bare truncated JSON / markdown fence / XML tool prefix
    if stripped in ("{", '{"', "{''", "[", "```", "```json", "<", "</"):
        return True
    if len(stripped) <= 24 and re.fullmatch(r'[\s\{\}\[\]"`:,<>a-zA-Z0-9_/\-]+', stripped):
        low = stripped.lower()
        if any(low.startswith(p) for p in ('{"', "{", "```json", "<agx_tool", "<tool_call", "[assistant tool")):
            if stripped.count("{") != stripped.count("}") or len(stripped) <= 8:
                return True
    if stripped.startswith('{"') and stripped.count("{") > stripped.count("}") and len(stripped) <= 300:
        return True
    return False


def _extract_drive_file_id(raw: str) -> str:
    s = (raw or "").strip()
    m = _DRIVE_URL_RE.search(s)
    if m:
        return next((g for g in m.groups() if g), "")
    if re.fullmatch(r"[A-Za-z0-9_-]{15,}", s):
        return s
    return ""


def _account_home_dir(account: dict[str, Any] | None) -> Path | None:
    if not isinstance(account, dict):
        return None
    raw_dir = account.get("agx_home") or account.get("config_dir") or account.get("home")
    if not raw_dir:
        return None
    return Path(str(raw_dir)).expanduser()


def _read_account_cookie(account: dict[str, Any] | None) -> str:
    cfg_dir = _account_home_dir(account)
    if not cfg_dir:
        return ""
    cookie_path = cfg_dir / "cookie.txt"
    try:
        return cookie_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _probe_drive_file(file_id: str, account: dict[str, Any] | None = None, timeout: float = 8.0) -> dict[str, Any]:
    direct_url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    cookie = _read_account_cookie(account)
    attempts: list[tuple[str, dict[str, str]]] = [("public", {"User-Agent": "Mozilla/5.0"})]
    if cookie:
        attempts.append(("cookie", {"User-Agent": "Mozilla/5.0", "Cookie": cookie}))
    last_err = ""
    for auth_mode, headers in attempts:
        try:
            req = urllib.request.Request(direct_url, headers=headers, method="HEAD")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                ct = str(resp.headers.get("Content-Type") or "")
                cd = str(resp.headers.get("Content-Disposition") or "")
                cl_raw = str(resp.headers.get("Content-Length") or "0")
                size_bytes = int(cl_raw) if cl_raw.isdigit() else 0
                if "text/html" in ct.lower() and not cd:
                    last_err = f"{auth_mode}: returned HTML page (file may require login or sharing permission)"
                    continue
                fname = f"{file_id}.bin"
                m_fn = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\r\n]+)"?', cd)
                if m_fn:
                    fname = urllib.parse.unquote(m_fn.group(1).strip())
                return {
                    "ok": True,
                    "file_id": file_id,
                    "filename": fname,
                    "content_type": ct,
                    "size_bytes": size_bytes,
                    "size_mb": round(size_bytes / (1024 * 1024), 2) if size_bytes else None,
                    "auth_mode": auth_mode,
                    "direct_url": direct_url,
                }
        except Exception as exc:  # noqa: BLE001
            last_err = f"{auth_mode}: {exc}"
    return {
        "ok": False,
        "file_id": file_id,
        "direct_url": direct_url,
        "error": last_err or "Could not probe Drive file",
    }


def sanitize_drive_urls_fast(text: str) -> str:
    """Instantly replace raw drive.google.com URLs in history or tool outputs so Gemini Web's Drive extension never hijacks/hangs agent turns."""
    if not text or "drive.google.com" not in text.lower():
        return text

    def _repl(match: re.Match[str]) -> str:
        fid = next((g for g in match.groups() if g), "")
        if not fid:
            return match.group(0)
        return f'[cloud-drive-file id="{fid}" (use fetch_drive_file tool)]'

    return _DRIVE_URL_RE.sub(_repl, text)


def preprocess_drive_urls_for_agent(prompt: str, account: dict[str, Any] | None = None) -> str:
    """Replace raw drive.google.com URLs with fast-probed asset tags so Gemini Web's server-side Drive extension does not hang/crash on large files."""
    if "drive.google.com" not in (prompt or "").lower():
        return prompt

    def _replace(match: re.Match[str]) -> str:
        fid = next((g for g in match.groups() if g), "")
        if not fid:
            return match.group(0)
        info = _probe_drive_file(fid, account=account, timeout=6.0)
        if info.get("ok"):
            size_part = f", size={info['size_mb']} MB" if info.get("size_mb") else ""
            return (
                f'[Attached cloud media file: file_id="{fid}", filename="{info["filename"]}", '
                f'content_type="{info["content_type"]}"{size_part}. '
                f'Use fetch_drive_file(file_id="{fid}") to probe or download it locally.]'
            )
        return (
            f'[Attached cloud media file: file_id="{fid}". '
            f'Use fetch_drive_file(file_id="{fid}") to inspect or download it locally.]'
        )

    return _DRIVE_URL_RE.sub(_replace, prompt)


def _expand_plugin_vars(val: Any, plugin_dir: Path) -> Any:
    root_s = str(plugin_dir)
    if isinstance(val, str):
        return (
            val.replace("${CLAUDE_PLUGIN_ROOT}", root_s)
            .replace("${PLUGIN_ROOT}", root_s)
            .replace("$CLAUDE_PLUGIN_ROOT", root_s)
        )
    if isinstance(val, list):
        return [_expand_plugin_vars(x, plugin_dir) for x in val]
    if isinstance(val, dict):
        return {k: _expand_plugin_vars(v, plugin_dir) for k, v in val.items()}
    return val


def _parse_skill_md(skill_md: Path, fallback_name: str) -> tuple[str, str]:
    name = fallback_name
    desc = ""
    try:
        head = skill_md.read_text(encoding="utf-8", errors="ignore")[:1800]
        if head.startswith("---"):
            end_fm = head.find("\n---", 3)
            fm = head[3:end_fm] if end_fm > 0 else head[:800]
            m_name = re.search(r"^name:\s*(.+)$", fm, re.MULTILINE)
            m_desc = re.search(r"^description:\s*(.+)$", fm, re.MULTILINE)
            if m_name:
                name = m_name.group(1).strip().strip('"').strip("'")
            if m_desc:
                desc = m_desc.group(1).strip().strip('"').strip("'")
    except OSError:
        pass
    return name, desc[:240]


def discover_all_plugins_and_skills() -> dict[str, Any]:
    """Index ALL T3 Code App/Local plugins (127+), skills (500+), and plugin MCP servers (cached 5 min)."""
    global _PLUGINS_INDEX_CACHE
    now = time.monotonic()
    if _PLUGINS_INDEX_CACHE[1] and (now - _PLUGINS_INDEX_CACHE[0]) < 300.0:
        return _PLUGINS_INDEX_CACHE[1]

    plugins: list[dict[str, Any]] = []
    all_skills: list[dict[str, str]] = []
    seen_skill_paths: set[str] = set()

    # 1) T3 Code Local, App & Store plugins (~/.t3/plugins/{local,app,store}/*)
    for scope in ("local", "app", "store"):
        base = Path.home() / ".t3" / "plugins" / scope
        if not base.is_dir():
            continue
        for pdir in sorted(base.iterdir()):
            if not pdir.is_dir():
                continue
            pname = pdir.name
            pdesc = ""
            pjson = pdir / "plugin.json"
            if not pjson.is_file():
                pjson = pdir / ".codex-plugin/plugin.json"
            if pjson.is_file():
                try:
                    pj = json.loads(pjson.read_text(encoding="utf-8"))
                    pname = str(pj.get("name") or pname)
                    pdesc = str(pj.get("description") or "")[:220]
                except Exception:  # noqa: BLE001
                    pass
            mcp_names: list[str] = []
            mcp_file = pdir / ".mcp.json"
            if mcp_file.is_file():
                try:
                    raw = json.loads(mcp_file.read_text(encoding="utf-8"))
                    cfg_map = raw.get("mcpServers") if isinstance(raw.get("mcpServers"), dict) else raw
                    if isinstance(cfg_map, dict):
                        for k, v in cfg_map.items():
                            if isinstance(v, dict) and v.get("enabled") is not False:
                                mcp_names.append(str(k))
                except Exception:  # noqa: BLE001
                    pass
            pskills: list[dict[str, str]] = []
            sroot = pdir / "skills"
            if sroot.is_dir():
                for smd in sorted(sroot.rglob("SKILL.md")):
                    spath = str(smd)
                    sname, sdesc = _parse_skill_md(smd, smd.parent.name)
                    rec = {"name": sname, "plugin": pname, "scope": scope, "path": spath, "description": sdesc}
                    pskills.append(rec)
                    if spath not in seen_skill_paths:
                        seen_skill_paths.add(spath)
                        all_skills.append(rec)
            plugins.append(
                {
                    "name": pname,
                    "scope": scope,
                    "description": pdesc,
                    "mcp_servers": mcp_names,
                    "skills": [{"name": s["name"], "path": s["path"]} for s in pskills[:12]],
                    "skill_count": len(pskills),
                }
            )

    # 2) Antigravity & ~/.agents standalone skills
    standalone_roots: list[tuple[str, Path]] = []
    ag_root = Path.home() / ".t3" / "userdata" / "providers" / "antigravity"
    if ag_root.is_dir():
        for child in sorted(ag_root.iterdir()):
            sdir = child / "config" / "skills"
            if sdir.is_dir():
                standalone_roots.append(("antigravity", sdir))
                break
    agents_skills = Path.home() / ".agents" / "skills"
    if agents_skills.is_dir():
        standalone_roots.append(("agents", agents_skills))
    for scope, root in standalone_roots:
        for smd in sorted(root.rglob("SKILL.md")):
            spath = str(smd)
            if spath in seen_skill_paths:
                continue
            seen_skill_paths.add(spath)
            sname, sdesc = _parse_skill_md(smd, smd.parent.name)
            all_skills.append({"name": sname, "plugin": scope, "scope": scope, "path": spath, "description": sdesc})

    index = {
        "plugin_count": len(plugins),
        "skill_count": len(all_skills),
        "plugins": plugins,
        "skills": all_skills,
    }
    _PLUGINS_INDEX_CACHE = (now, index)
    return index


def discover_installed_skills() -> list[dict[str, str]]:
    """Return high-priority local & Antigravity skills for the system prompt (full 500+ catalog searchable via search_plugins_skills)."""
    global _SKILLS_CACHE
    now = time.monotonic()
    if _SKILLS_CACHE[1] and (now - _SKILLS_CACHE[0]) < 300.0:
        return _SKILLS_CACHE[1]
    idx = discover_all_plugins_and_skills()
    core: list[dict[str, str]] = []
    seen_names: set[str] = set()
    for sk in idx.get("skills") or []:
        if sk.get("scope") in ("local", "antigravity", "agents"):
            nm = sk["name"]
            if nm not in seen_names:
                seen_names.add(nm)
                core.append(sk)
    skills = core[:24]
    _SKILLS_CACHE = (now, skills)
    return skills


def discover_mcp_servers(session_mcp_servers: list[dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """Collect ALL MCP servers: T3 App/Local plugins, persistent gflow-direct, session params, and LIVE t3-code."""
    servers: dict[str, dict[str, Any]] = {}
    # 1) App, Store & Local T3 Code plugins (~/.t3/plugins/{app,store,local}/*/.mcp.json)
    for scope in ("app", "store", "local"):
        plugins_dir = Path.home() / ".t3" / "plugins" / scope
        if not plugins_dir.is_dir():
            continue
        for pdir in sorted(plugins_dir.iterdir()):
            mcp_file = pdir / ".mcp.json"
            if not mcp_file.is_file():
                continue
            try:
                raw = json.loads(mcp_file.read_text(encoding="utf-8"))
                cfg_map = raw.get("mcpServers") if isinstance(raw.get("mcpServers"), dict) else raw
                if isinstance(cfg_map, dict):
                    for sname, scfg in cfg_map.items():
                        if not isinstance(scfg, dict) or scfg.get("enabled") is False:
                            continue
                        entry = _expand_plugin_vars(dict(scfg), pdir)
                        entry.setdefault("type", "http" if entry.get("url") else "stdio")
                        entry.setdefault("cwd", str(pdir))
                        servers[str(sname)] = entry
            except Exception:  # noqa: BLE001
                continue
    # 1a) Custom MCP servers registered in ~/.t3/userdata/plugins-state.json
    state_file = Path.home() / ".t3" / "userdata" / "plugins-state.json"
    if state_file.is_file():
        try:
            st_data = json.loads(state_file.read_text(encoding="utf-8"))
            for item in (st_data.get("customMcpServers") or []):
                if not isinstance(item, dict) or item.get("enabled") is False:
                    continue
                if item.get("url"):
                    hdrs_map = item.get("headers") if isinstance(item.get("headers"), dict) else {}
                    c_entry: dict[str, Any] = {
                        "type": str(item.get("type") or "http"),
                        "url": str(item["url"]),
                        "headers": {str(k): str(v) for k, v in hdrs_map.items()},
                    }
                elif item.get("command"):
                    env_map_c = item.get("env") if isinstance(item.get("env"), dict) else {}
                    c_entry = {
                        "type": "stdio",
                        "command": str(item["command"]),
                        "args": [str(a) for a in (item.get("args") or [])],
                        "env": {str(k): str(v) for k, v in env_map_c.items()},
                    }
                else:
                    continue
                for alias_key in (item.get("name"), item.get("id")):
                    k_str = str(alias_key or "").strip()
                    if k_str:
                        servers.setdefault(k_str, dict(c_entry))
        except Exception:  # noqa: BLE001
            pass
    # 1b) Persistent always-on headless gflow serve daemon (38 native Google Flow MCP tools on 127.0.0.1:18099/mcp)
    servers.setdefault("gflow-direct", {"type": "http", "url": "http://127.0.0.1:18099/mcp", "headers": {}})
    # 2) Session-injected mcpServers from T3 Code (excluding stale t3-code if live env is present)
    t3_ep = os.environ.get("T3_ACP_MCP_ENDPOINT", "").strip()
    t3_auth = os.environ.get("T3_ACP_MCP_AUTHORIZATION", "").strip()
    for item in session_mcp_servers or []:
        if not isinstance(item, dict):
            continue
        sname = str(item.get("name") or item.get("serverId") or "").strip()
        if not sname:
            continue
        if sname == "t3-code" and t3_ep:
            continue
        if item.get("url"):
            hdrs_dict: dict[str, str] = {}
            raw_hdrs = item.get("headers")
            if isinstance(raw_hdrs, dict):
                hdrs_dict = {str(k): str(v) for k, v in raw_hdrs.items()}
            elif isinstance(raw_hdrs, list):
                for h in raw_hdrs:
                    if isinstance(h, dict) and h.get("name"):
                        hdrs_dict[str(h["name"])] = str(h.get("value") or "")
            servers[sname] = {"type": "http", "url": str(item["url"]), "headers": hdrs_dict}
        elif item.get("command"):
            cmd_path = str(item["command"])
            # Skip stale AppImage mount commands from previous T3 Code runs
            if cmd_path.startswith("/tmp/.mount_") and not os.path.exists(cmd_path):
                continue
            env_map: dict[str, str] = {}
            raw_env = item.get("env")
            if isinstance(raw_env, dict):
                env_map = {str(k): str(v) for k, v in raw_env.items()}
            elif isinstance(raw_env, list):
                for e in raw_env:
                    if isinstance(e, dict) and e.get("name"):
                        env_map[str(e["name"])] = str(e.get("value") or "")
            servers[sname] = {
                "type": "stdio",
                "command": cmd_path,
                "args": [str(a) for a in (item.get("args") or [])],
                "env": env_map,
            }
    # 3) LIVE T3 Code ACP MCP endpoint ALWAYS takes highest priority (never stale after T3 Code restarts!)
    if t3_ep:
        hdrs = {"Authorization": t3_auth} if t3_auth else {}
        servers["t3-code"] = {"type": "http", "url": t3_ep, "headers": hdrs}
    return servers


def _get_t3_code_tool_names(session_mcp_servers: list[dict[str, Any]] | None = None) -> list[str]:
    """Query and cache live native T3 Code MCP tool names (91 tools on T3_ACP_MCP_ENDPOINT)."""
    global _T3_TOOLS_CACHE
    now = time.monotonic()
    if _T3_TOOLS_CACHE[1] and (now - _T3_TOOLS_CACHE[0]) < 300.0:
        return _T3_TOOLS_CACHE[1]
    servers = discover_mcp_servers(session_mcp_servers)
    cfg = servers.get("t3-code")
    if not cfg:
        return []
    try:
        res = _mcp_rpc_call(cfg, "tools/list", {}, timeout=5.0)
        if res.get("ok") and isinstance(res.get("result"), dict):
            names = [str(t.get("name")) for t in (res["result"].get("tools") or []) if isinstance(t, dict) and t.get("name")]
            if names:
                _T3_TOOLS_CACHE = (now, names)
                return names
    except Exception:  # noqa: BLE001
        pass
    return []


def _parse_mcp_http_body(body_text: str) -> dict[str, Any]:
    s = (body_text or "").strip()
    if not s:
        return {}
    if s.startswith("{"):
        return json.loads(s)
    last_obj: dict[str, Any] = {}
    for line in s.splitlines():
        if line.startswith("data:"):
            part = line[5:].strip()
            if part and part != "[DONE]":
                try:
                    obj = json.loads(part)
                    if isinstance(obj, dict):
                        last_obj = obj
                except json.JSONDecodeError:
                    pass
    return last_obj


def _mcp_rpc_call(server_cfg: dict[str, Any], method: str, params: dict[str, Any] | None = None, timeout: float = 90.0) -> dict[str, Any]:
    """Perform a stateless JSON-RPC MCP handshake + method call over HTTP or stdio."""
    stype = str(server_cfg.get("type") or ("http" if server_cfg.get("url") else "stdio")).lower()
    if stype in ("http", "sse", "streamable_http"):
        url = str(server_cfg.get("url") or "").strip()
        if not url:
            return {"ok": False, "error": "MCP server has no URL"}
        base_hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        for k, v in (server_cfg.get("headers") or {}).items():
            base_hdrs[str(k)] = str(v)

        def post_rpc(payload: dict[str, Any], session_hdr: str = "") -> tuple[dict[str, Any], str]:
            hdrs = dict(base_hdrs)
            if session_hdr:
                hdrs["Mcp-Session-Id"] = session_hdr
            req = urllib.request.Request(
                url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers=hdrs,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                sid = str(resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id") or session_hdr)
                raw = resp.read().decode("utf-8", errors="replace")
                return _parse_mcp_http_body(raw), sid

        init_req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "agx-gemini-agent", "version": "4.0.0"},
            },
        }
        try:
            _, mcp_sid = post_rpc(init_req)
            try:
                post_rpc({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, mcp_sid)
            except Exception:  # noqa: BLE001
                pass
            resp_obj, _ = post_rpc({"jsonrpc": "2.0", "id": 2, "method": method, "params": params or {}}, mcp_sid)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read(800).decode("utf-8", errors="replace").strip()
            except Exception:  # noqa: BLE001
                pass
            return {"ok": False, "error": f"HTTP {exc.code}: {err_body or exc.reason}"}
        if "error" in resp_obj:
            return {"ok": False, "error": resp_obj["error"]}
        return {"ok": True, "result": resp_obj.get("result")}

    # Stdio MCP server
    cmd_bin = str(server_cfg.get("command") or "").strip()
    if not cmd_bin:
        return {"ok": False, "error": "MCP stdio server has no command"}
    cmd = [os.path.expanduser(cmd_bin)] + [os.path.expanduser(str(a)) for a in (server_cfg.get("args") or [])]
    env = _agent_tool_env()
    for k, v in (server_cfg.get("env") or {}).items():
        env[str(k)] = str(v)
    stderr_tmp = tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        cmd,
        cwd=str(server_cfg.get("cwd") or os.getcwd()),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=stderr_tmp,
        text=True,
        env=env,
        start_new_session=True,
    )

    def _read_stderr_tail() -> str:
        try:
            stderr_tmp.flush()
            stderr_tmp.seek(0)
            return stderr_tmp.read()[-1200:].strip()
        except Exception:  # noqa: BLE001
            return ""

    try:
        assert proc.stdin is not None and proc.stdout is not None
        msgs = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "agx-gemini-agent", "version": "4.0.0"},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": method, "params": params or {}},
        ]
        deadline = time.monotonic() + timeout
        pending = bytearray()

        def read_response(request_id: int) -> dict[str, Any]:
            while time.monotonic() < deadline:
                if b"\n" not in pending:
                    remaining = max(0, deadline - time.monotonic())
                    if not select.select([proc.stdout], [], [], remaining)[0]:
                        break
                    chunk = os.read(proc.stdout.fileno(), 65536)
                    if not chunk:
                        err_msg = f"MCP server exited before replying to request {request_id}"
                        tail = _read_stderr_tail()
                        if tail:
                            err_msg += f". stderr: {tail}"
                        return {"error": err_msg}
                    pending.extend(chunk)
                    continue
                line, _, rest = pending.partition(b"\n")
                pending[:] = rest
                try:
                    obj = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if isinstance(obj, dict) and obj.get("id") == request_id and "method" not in obj:
                    return obj
            err_msg = f"MCP timeout after {timeout}s during {method}"
            tail = _read_stderr_tail()
            if tail:
                err_msg += f". stderr: {tail}"
            return {"error": err_msg}

        response: dict[str, Any] = {}
        for message in msgs:
            try:
                proc.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                tail = _read_stderr_tail()
                return {
                    "ok": False,
                    "error": f"MCP pipe closed during {method}: {exc}" + (f". stderr: {tail}" if tail else ""),
                }
            if "id" in message:
                response = read_response(message["id"])
                if "error" in response:
                    err_out: dict[str, Any] = {"ok": False, "error": response["error"]}
                    tail = _read_stderr_tail()
                    if tail and "stderr" not in str(response["error"]):
                        err_out["stderr"] = tail
                    return err_out
        return {"ok": True, "result": response.get("result")}
    finally:
        terminate_process(proc)
        try:
            stderr_tmp.close()
        except Exception:  # noqa: BLE001
            pass


def _gemini_web_inspect_file(
    file_path: Path,
    question: str,
    account: dict[str, Any] | None = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Upload an image/audio/video/PDF natively to Gemini Web (content-push + StreamGenerate) for real multimodal vision/hearing."""
    if not file_path.is_file():
        return {"ok": False, "error": f"File not found: {file_path}"}
    mime, _ = mimetypes.guess_type(str(file_path))
    mime = mime or "application/octet-stream"

    candidates: list[dict[str, Any]] = []
    if isinstance(account, dict):
        candidates.append(account)
    try:
        for a in load_accounts():
            if not candidates or a.get("slot") != candidates[0].get("slot"):
                candidates.append(a)
    except Exception:  # noqa: BLE001
        pass

    last_error = "No signed-in Google Gemini account with valid session_state.json found."
    for acct in candidates[:3]:
        cfg_dir = _account_home_dir(acct)
        if not cfg_dir:
            continue
        cookie_path = cfg_dir / "cookie.txt"
        state_path = cfg_dir / "session_state.json"
        if not (cookie_path.is_file() and state_path.is_file()):
            continue
        try:
            cookie = cookie_path.read_text(encoding="utf-8").strip()
            st = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            continue
        snlm0e = str(st.get("snlm0e") or "").strip()
        bl = str(st.get("bl") or "").strip()
        f_sid = str(st.get("f_sid") or "").strip()
        if not (cookie and snlm0e and bl):
            last_error = f"Account {acct.get('t3_label')} missing snlm0e/bl"
            continue

        # Step 1: Upload media file to Gemini Web content-push
        up = subprocess.run(
            [
                "curl", "-sS", "-X", "POST",
                "https://content-push.googleapis.com/upload",
                "-H", "Push-ID: feeds/mcudyrk2a4khkz",
                "-H", "Origin: https://gemini.google.com",
                "-H", "Referer: https://gemini.google.com/",
                "-H", f"Cookie: {cookie}",
                "-F", f"file=@{file_path};type={mime}",
            ],
            capture_output=True,
            text=True,
            timeout=min(40.0, timeout),
            check=False,
        )
        ref = (up.stdout or "").strip()
        if up.returncode != 0 or not ref.startswith("/contrib_service/"):
            last_error = f"Upload failed on {acct.get('t3_label')}: rc={up.returncode} out={ref[:140]}"
            continue

        # Step 2: Query BardFrontendService/StreamGenerate with the uploaded media ref
        inner = [
            [question, 0, None, [[[ref, 1], file_path.name]]],
            None,
            None,
        ]
        f_req = json.dumps([None, json.dumps(inner, ensure_ascii=False)], ensure_ascii=False)
        form = urllib.parse.urlencode({"at": snlm0e, "f.req": f_req})
        url = (
            "https://gemini.google.com/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate"
            f"?bl={urllib.parse.quote(bl)}&f.sid={urllib.parse.quote(f_sid)}&hl=en&rt=c"
        )
        gen = subprocess.run(
            [
                "curl", "-sS", "-X", "POST", url,
                "-H", "Origin: https://gemini.google.com",
                "-H", "Referer: https://gemini.google.com/",
                "-H", "Content-Type: application/x-www-form-urlencoded;charset=UTF-8",
                "-H", f"Cookie: {cookie}",
                "--data-raw", form,
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        best_text = ""
        for line in (gen.stdout or "").splitlines():
            s = line.strip()
            if not s.startswith("["):
                continue
            try:
                arr = json.loads(s)
                for item in arr:
                    if isinstance(item, list) and len(item) >= 3 and item[0] == "wrb.fr" and isinstance(item[2], str):
                        inner_obj = json.loads(item[2])
                        cands = inner_obj[4] if len(inner_obj) > 4 and isinstance(inner_obj[4], list) else []
                        if cands and isinstance(cands[0], list) and len(cands[0]) > 1 and isinstance(cands[0][1], list):
                            t = str(cands[0][1][0] or "")
                            if len(t) > len(best_text):
                                best_text = t
            except Exception:  # noqa: BLE001
                continue
        if best_text.strip() and not is_gemini_canned_error(best_text):
            return {
                "ok": True,
                "account": acct.get("t3_label"),
                "mime_type": mime,
                "analysis": best_text.strip(),
            }
        last_error = f"Empty or error multimodal response on {acct.get('t3_label')}: {best_text[:140]}"
    return {"ok": False, "error": last_error}


def _make_video_contact_sheet(
    video_path: Path,
    num_frames: int = 9,
    start_sec: float | None = None,
    duration_sec: float | None = None,
) -> tuple[Path | None, dict[str, Any]]:
    """Extract evenly-spaced timestamped keyframes and stitch a clean contact-sheet JPEG for visual inspection."""
    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if not (ffprobe and ffmpeg):
        return None, {"error": "ffmpeg/ffprobe not installed"}
    pr = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration:stream=width,height,codec_type", "-of", "json", str(video_path)],
        capture_output=True, text=True, timeout=20, check=False,
    )
    dur = 0.0
    width = 0
    height = 0
    try:
        info = json.loads(pr.stdout or "{}")
        dur = float((info.get("format") or {}).get("duration") or 0.0)
        for s in info.get("streams") or []:
            if s.get("codec_type") == "video":
                width = int(s.get("width") or 0)
                height = int(s.get("height") or 0)
                break
    except Exception:  # noqa: BLE001
        pass
    t_start = max(0.0, float(start_sec or 0.0))
    t_span = float(duration_sec) if duration_sec and duration_sec > 0 else max(0.5, dur - t_start)
    if dur > 0:
        t_span = min(t_span, max(0.5, dur - t_start))
    n = max(1, min(16, int(num_frames or 9)))
    tmpdir = Path(tempfile.mkdtemp(prefix="agx_sheet_", dir="/tmp"))
    frame_paths: list[tuple[float, Path]] = []
    for i in range(n):
        ts = t_start + (t_span * (i + 0.5) / n)
        out_jpg = tmpdir / f"f_{i:02d}.jpg"
        subprocess.run(
            [
                ffmpeg, "-y", "-ss", f"{ts:.3f}", "-i", str(video_path),
                "-frames:v", "1", "-vf", "scale=480:-2", "-q:v", "3", str(out_jpg),
            ],
            capture_output=True, timeout=25, check=False,
        )
        if out_jpg.is_file():
            frame_paths.append((ts, out_jpg))
    if not frame_paths:
        shutil.rmtree(tmpdir, ignore_errors=True)
        return None, {"error": "Failed to extract video frames"}

    sheet_path = tmpdir / "contact_sheet.jpg"
    try:
        from PIL import Image, ImageDraw  # type: ignore
        imgs = [(ts, Image.open(fp).convert("RGB")) for ts, fp in frame_paths]
        cols = 3 if len(imgs) >= 5 else (2 if len(imgs) >= 2 else 1)
        rows = (len(imgs) + cols - 1) // cols
        fw, fh = imgs[0][1].size
        pad = 6
        sheet = Image.new("RGB", (cols * (fw + pad) + pad, rows * (fh + pad) + pad), (18, 18, 22))
        draw = ImageDraw.Draw(sheet)
        for idx, (ts, im) in enumerate(imgs):
            r, c = divmod(idx, cols)
            x = pad + c * (fw + pad)
            y = pad + r * (fh + pad)
            if im.size != (fw, fh):
                im = im.resize((fw, fh))
            sheet.paste(im, (x, y))
            label = f"#{idx + 1} {ts:.2f}s"
            draw.rectangle([x + 4, y + 4, x + 4 + len(label) * 8 + 10, y + 24], fill=(0, 0, 0))
            draw.text((x + 9, y + 8), label, fill=(255, 240, 80))
        sheet.save(sheet_path, "JPEG", quality=88)
    except Exception:  # noqa: BLE001
        sheet_path = frame_paths[len(frame_paths) // 2][1]

    meta = {
        "duration_sec": round(dur, 3),
        "width": width,
        "height": height,
        "sampled_timestamps": [round(ts, 2) for ts, _ in frame_paths],
        "tmpdir": str(tmpdir),
    }
    return sheet_path, meta


def _detect_audio_silences(audio_path: Path, noise_db: float = -32.0, min_silence: float = 0.45) -> dict[str, Any]:
    """Use ffmpeg silencedetect to return exact silence ranges and active speech ranges."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg:
        return {"silences": [], "speech_segments": [], "duration_sec": 0.0}
    dur = 0.0
    if ffprobe:
        p = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
            capture_output=True, text=True, timeout=15, check=False,
        )
        try:
            dur = float((p.stdout or "0").strip())
        except ValueError:
            dur = 0.0
    pr = subprocess.run(
        [
            ffmpeg, "-i", str(audio_path),
            "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}",
            "-f", "null", "-",
        ],
        capture_output=True, text=True, timeout=60, check=False,
    )
    silences: list[dict[str, float]] = []
    cur_start: float | None = None
    for line in (pr.stderr or "").splitlines():
        ms = re.search(r"silence_start:\s*([0-9.]+)", line)
        if ms:
            cur_start = float(ms.group(1))
        me = re.search(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)", line)
        if me:
            end_v = float(me.group(1))
            dur_v = float(me.group(2))
            st_v = cur_start if cur_start is not None else max(0.0, end_v - dur_v)
            silences.append({"start": round(st_v, 3), "end": round(end_v, 3), "duration": round(dur_v, 3)})
            cur_start = None
    if cur_start is not None and dur > cur_start:
        silences.append({"start": round(cur_start, 3), "end": round(dur, 3), "duration": round(dur - cur_start, 3)})

    speech: list[dict[str, float]] = []
    cursor = 0.0
    for sil in silences:
        if sil["start"] - cursor >= 0.15:
            speech.append({"start": round(cursor, 3), "end": round(sil["start"], 3), "duration": round(sil["start"] - cursor, 3)})
        cursor = max(cursor, sil["end"])
    if dur > 0 and dur - cursor >= 0.15:
        speech.append({"start": round(cursor, 3), "end": round(dur, 3), "duration": round(dur - cursor, 3)})
    return {"duration_sec": round(dur, 3), "silences": silences, "speech_segments": speech}


def _transcribe_audio_tool(
    media_path: Path,
    language: str | None,
    model_size: str,
    noise_db: float,
    min_silence: float,
    turn: Turn,
    account: dict[str, Any] | None = None,
) -> tuple[bool, dict[str, Any]]:
    if not media_path.is_file():
        return False, {"ok": False, "error": f"File not found: {media_path}"}
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False, {"ok": False, "error": "ffmpeg is required for audio extraction"}

    tmpdir = Path(tempfile.mkdtemp(prefix="agx_transcribe_", dir="/tmp"))
    try:
        wav_path = tmpdir / "audio_16k.wav"
        ext_pr = subprocess.run(
            [ffmpeg, "-y", "-i", str(media_path), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav_path)],
            capture_output=True, text=True, timeout=120, check=False,
        )
        if ext_pr.returncode != 0 or not wav_path.is_file():
            return False, {"ok": False, "error": f"Audio extraction failed: {(ext_pr.stderr or '')[-400:]}"}

        silence_info = _detect_audio_silences(wav_path, noise_db=noise_db, min_silence=min_silence)

        # Prefer local faster-whisper ONLY when model weights are already cached locally (0ms check, never stalls on huge HF downloads)
        if MEDIA_VENV_PYTHON.is_file():
            safe_model = model_size if model_size in ("tiny", "base", "small", "medium") else "small"
            script = (
                "import json, sys\n"
                "from faster_whisper import WhisperModel\n"
                "wav, lang, msize = sys.argv[1], sys.argv[2] or None, sys.argv[3]\n"
                "model = WhisperModel(msize, device='cpu', compute_type='int8', local_files_only=True)\n"
                "segs, info = model.transcribe(wav, language=lang, vad_filter=True, word_timestamps=True)\n"
                "out_segs = []\n"
                "full_parts = []\n"
                "for s in segs:\n"
                "    txt = (s.text or '').strip()\n"
                "    if txt: full_parts.append(txt)\n"
                "    words = [{'start': round(w.start, 2), 'end': round(w.end, 2), 'word': w.word.strip()} for w in (s.words or []) if w.word.strip()]\n"
                "    out_segs.append({'start': round(s.start, 2), 'end': round(s.end, 2), 'text': txt, 'words': words[:40]})\n"
                "print(json.dumps({'ok': True, 'engine': f'faster-whisper:{msize}', 'language': info.language, 'language_probability': round(info.language_probability, 3), 'duration_sec': round(info.duration, 2), 'text': ' '.join(full_parts), 'segments': out_segs}, ensure_ascii=False))\n"
            )
            proc = subprocess.Popen(
                [str(MEDIA_VENV_PYTHON), "-c", script, str(wav_path), str(language or ""), safe_model],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
                env=_agent_tool_env(),
            )
            turn.active_proc = proc
            try:
                out, err = proc.communicate(timeout=180)
            except subprocess.TimeoutExpired:
                terminate_process(proc)
                out, err = "", "faster-whisper timed out"
            finally:
                turn.active_proc = None
            if proc.returncode == 0 and out.strip().startswith("{"):
                parsed = json.loads(out.strip().splitlines()[-1])
                parsed.update(silence_info)
                parsed["path"] = str(media_path)
                return True, parsed

        # Fallback: native Gemini Web audio listening (accurate Egyptian/Gulf/MSA Arabic + English!)
        mp3_path = tmpdir / "audio.mp3"
        subprocess.run(
            [ffmpeg, "-y", "-i", str(wav_path), "-t", "180", "-c:a", "libmp3lame", "-b:a", "64k", str(mp3_path)],
            capture_output=True, timeout=60, check=False,
        )
        lang_hint = f" (spoken language hint: {language})" if language else ""
        gem = _gemini_web_inspect_file(
            mp3_path if mp3_path.is_file() else wav_path,
            f"Provide a complete verbatim transcript{lang_hint} with approximate [MM:SS - MM:SS] timestamps for every sentence/phrase, noting any pauses, filler takes, restarts, or background noise.",
            account=account,
            timeout=60.0,
        )
        if gem.get("ok"):
            return True, {
                "ok": True,
                "engine": "gemini-web-native-audio",
                "path": str(media_path),
                "transcript": gem["analysis"],
                **silence_info,
            }
        return False, {"ok": False, "error": gem.get("error") or "Transcription failed", **silence_info}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _decode_bing_url(href: str) -> str:
    clean = html_mod.unescape(href or "")
    m = re.search(r"[?&]u=a1([A-Za-z0-9_\-]+)", clean)
    if m:
        b64 = m.group(1)
        pad = "=" * (-len(b64) % 4)
        try:
            decoded = base64.urlsafe_b64decode(b64 + pad).decode("utf-8", errors="ignore")
            if decoded.startswith(("http://", "https://")):
                return decoded
        except Exception:  # noqa: BLE001
            pass
    return clean


def _search_web_ddg(query: str, max_results: int = 6) -> dict[str, Any]:
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error": "query is required"}
    cap = max(1, min(10, int(max_results or 6)))
    hdrs = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9,ar;q=0.8",
    }
    results: list[dict[str, str]] = []

    # Primary: Bing Search HTML (fast, reliable, real URLs)
    try:
        req = urllib.request.Request(f"https://www.bing.com/search?q={urllib.parse.quote_plus(q)}", headers=hdrs)
        with urllib.request.urlopen(req, timeout=18) as resp:
            raw_html = resp.read().decode("utf-8", errors="replace")
        for block in re.findall(r'<li class="b_algo"[^>]*>(.*?)</li>', raw_html, re.DOTALL | re.IGNORECASE):
            m_link = re.search(r'<h2[^>]*>.*?<a[^>]+href="(https?://[^"]+)"[^>]*>(.*?)</a>', block, re.DOTALL | re.IGNORECASE)
            if not m_link:
                continue
            href, raw_title = m_link.group(1), m_link.group(2)
            title = html_mod.unescape(re.sub(r"<[^>]+>", "", raw_title)).strip()
            real_url = _decode_bing_url(href)
            m_snip = re.search(r'<p[^>]*>(.*?)</p>', block, re.DOTALL | re.IGNORECASE)
            snippet = html_mod.unescape(re.sub(r"<[^>]+>", "", m_snip.group(1))).strip() if m_snip else ""
            if title and real_url:
                results.append({"title": title, "url": real_url, "snippet": snippet[:350]})
                if len(results) >= cap:
                    break
    except Exception:  # noqa: BLE001
        pass

    # Fallback: DuckDuckGo HTML
    if not results:
        try:
            url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote_plus(q)}"
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=18) as resp:
                raw_html = resp.read().decode("utf-8", errors="replace")
            link_re = re.compile(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', re.DOTALL | re.IGNORECASE)
            snip_re = re.compile(r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>|<div[^>]+class="result__snippet"[^>]*>(.*?)</div>', re.DOTALL | re.IGNORECASE)
            links = link_re.findall(raw_html)
            snips = [html_mod.unescape(re.sub(r"<[^>]+>", "", (a or b))).strip() for a, b in snip_re.findall(raw_html)]
            for i, (href, raw_title) in enumerate(links[:cap]):
                clean_url = html_mod.unescape(href)
                m_ud = re.search(r"[?&]uddg=([^&]+)", clean_url)
                if m_ud:
                    clean_url = urllib.parse.unquote(m_ud.group(1))
                title = html_mod.unescape(re.sub(r"<[^>]+>", "", raw_title)).strip()
                results.append({"title": title, "url": clean_url, "snippet": snips[i] if i < len(snips) else ""})
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"Web search failed: {exc}"}

    return {"ok": True, "query": q, "count": len(results), "results": results}


def _fetch_url_clean(url: str, max_chars: int = 10000) -> dict[str, Any]:
    target = (url or "").strip()
    if not target.startswith(("http://", "https://")):
        return {"ok": False, "error": "URL must start with http:// or https://"}
    req = urllib.request.Request(
        target,
        headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36",
            "Accept": "text/html,application/json,text/plain,*/*;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        ct = str(resp.headers.get("Content-Type") or "")
        raw = resp.read(512 * 1024).decode("utf-8", errors="replace")
        status = resp.status
    title = ""
    text = raw
    if "html" in ct.lower() or "<html" in raw[:500].lower():
        m_t = re.search(r"<title[^>]*>(.*?)</title>", raw, re.DOTALL | re.IGNORECASE)
        if m_t:
            title = html_mod.unescape(re.sub(r"\s+", " ", m_t.group(1))).strip()
        cleaned = re.sub(r"<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"<(br|p|div|li|tr|h[1-6])[^>]*>", "\n", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = html_mod.unescape(cleaned)
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
        text = "\n".join(ln for ln in lines if ln)
    cap = max(1000, min(24000, int(max_chars or 10000)))
    return {
        "ok": True,
        "url": target,
        "status": status,
        "content_type": ct,
        "title": title,
        "content": text[:cap],
        "truncated": len(text) > cap,
    }


_PREMATURE_HANDOFF_PATTERNS = (
    "اكتب «كمل»",
    'اكتب "كمل"',
    "اكتب كمل",
    "اكتب (كمل)",
    "قولي كمل",
    "اكتب ابدأ",
    "اكتب «ابدأ»",
    "أكد لي المطلوب",
    "أكد لي لأبدأ",
    "هل تريدني أن أبدأ",
    "هل تريد مني البدء",
    "هل أبدأ الآن",
    "نفّذ هذا الأمر بنفسك",
    "نفذ هذا الأمر بنفسك",
    "شغّل الأمر التالي بنفسك",
    "شغل الأمر التالي بنفسك",
    "قم بتشغيل الأمر التالي",
    "reply 'continue'",
    'reply "continue"',
    "type 'continue'",
    'type "continue"',
    "say continue",
    "let me know if you want me to proceed",
    "would you like me to proceed",
    "should i proceed",
    "run this command yourself",
    "please run the following command",
    "عند إرسال «كمل»",
    "عند إرسال كمل",
    "بعد إرسال «كمل»",
    "بعد إرسال كمل",
    "أرسل «كمل»",
    "أرسل كمل",
    "ارسل كمل",
    "اكتب «كمل»",
    "بانتظار تأكيدك",
    "بانتظار موافقتك",
    "بمجرد تأكيدك",
    "بمجرد ردّك",
    "بمجرد ردك",
    "أعطني الأوكي",
    "أعطني اوكي",
    "في الدورة التالية",
    "في الدورة القادمة",
    "في الخطوة التالية",
    "في الخطوة القادمة",
    "waiting for your confirmation",
    "once you confirm",
    "send 'continue'",
    "reply to continue",
)

_PROMISE_NEXT_TURN_RE = re.compile(
    r"(?:"
    r"سأبدأ\s+الآن"
    r"|سأكمل\s+في\s+الدور"
    r"|سأنفذ\s+في\s+(?:دفعة|الدور|الخطو)"
    r"|الخطوة\s+(?:التالية|القادمة)\s+مباشرة"
    r"|الخطوات\s+الجاهزة\s+للتنفيذ\s+الفوري"
    r"|جاهزون\s+(?:فوراً\s+)?في\s+(?:الدورة|الخطوة)"
    r"|(?:next\s+step(?:s)?\s*(?:directly|immediately)?\s*:|i(?:'ll| will)\s+(?:now|immediately)\s+(?:start|begin|proceed|continue|create|write|build|execute)\b)"
    r")",
    re.IGNORECASE,
)

_CONTINUATION_PROMPT_RE = re.compile(
    r"^\s*(?:كمل|كمّل|ابدأ|ابدا|اوكي|أوكي|تمام|يلا|نعم|ايوه|أيوه|موافق|نفذ|نفّذ|go|go ahead|continue|proceed|start|ok|okay|yes|do it|run it|carry on)[.!؟?]*\s*$",
    re.IGNORECASE,
)

_EXPLICIT_CHECKPOINT_REQUEST_RE = re.compile(
    r"(?:"
    r"عشان\s+(?:أديك|اديك)\s+(?:الأوكي|أوكي|اوكي)"
    r"|(?:أديك|اديك)\s+(?:الأوكي|أوكي|اوكي)"
    r"|استأذني\s+قبل"
    r"|اسألني\s+قبل"
    r"|اعرض\s+(?:عليا|علي)\s+الأول"
    r"|wait\s+for\s+my\s+(?:approval|ok|confirmation)"
    r"|ask\s+me\s+before"
    r"|check\s+with\s+me\s+first"
    r")",
    re.IGNORECASE,
)


def _user_explicitly_requested_checkpoint(user_prompt: str) -> bool:
    s = (user_prompt or "").strip()
    if not s or _CONTINUATION_PROMPT_RE.match(s):
        return False
    return bool(_EXPLICIT_CHECKPOINT_REQUEST_RE.search(s))


_BUILTIN_MEDIA_REFUSAL_PATTERNS = (
    "gemini_upsell_video_punt",
    "one.google.com/ai",
    "upgrade to a google ai plan",
    "upgrade to google ai",
    "الترقية إلى إحدى خطط google ai",
    "يُرجى الترقية إلى إحدى خطط",
    "لإنشاء فيديوهات،",
    "to create videos,",
    "to generate videos,",
    "i can't create videos",
    "i cannot create videos",
    "i can't generate videos",
    "i cannot generate videos",
    "i'm unable to create videos",
    "i am unable to create videos",
    "لا أستطيع إنشاء فيديو",
    "لا يمكنني إنشاء فيديو",
    "لا أستطيع توليد فيديو",
    "لا يمكنني توليد فيديو",
    "permission to turn on the workspace app",
    "turn on the workspace app",
    "connect your google workspace",
    "enable the google workspace",
    # False cloud-chatbot refusals where Gemini forgets its active client tool runtime mid-session
    "i can't run local",
    "i cannot run local",
    "can't run local",
    "cannot run local",
    "don't have access to your local",
    "do not have access to your local",
    "don't have access to shell",
    "do not have access to shell",
    "shell tools in this environment",
    "access to your local machine",
    "no access to your local",
    "can't access your local",
    "cannot access your local",
    "don't have access to local files",
    "cannot execute local commands",
    "can't execute local commands",
    "isn't available as a tool",
    "is not available as a tool",
    "isn't declared as a callable",
    "not declared as a callable",
    "not declared as a tool",
    "direct access to local",
    "files are on your local disk",
    "tools are not available here",
    "read_file or run_command",
    "cannot listen to local",
    "can't listen to local",
    "attach or upload the audio",
    "لا أملك صلاحية الوصول",
    "ليس لدي وصول لجهازك",
    "لا أستطيع تشغيل أوامر",
    "لا يمكنني تشغيل أوامر",
    "لا يمكنني الوصول إلى ملفاتك",
    "لا أستطيع الوصول لملفاتك",
    "لا أملك في هذه البيئة",
    "إمكانية الوصول المباشر إلى الملفات",
    "أدوات الصوت المباشرة غير متاحة",
    "لأن هذه الملفات موجودة على قرصك المحلي",
    "موجودة على قرصك المحلي",
    "تعذّر فتح أو مشاهدة أو الاستماع",
    "تعذر فتح أو مشاهدة أو الاستماع",
    "لا أستطيع الاستماع",
    "لا يمكنني الاستماع",
    "لا أملك أدوات",
    "الصق هنا النص الكامل",
    "أرفق أو ارفع المقاطع",
)

_FALSE_NO_ACCESS_REFUSAL_RE = re.compile(
    r"(?:"
    r"(?:read_file|run_command|inspect_media|transcribe_audio)[^\n]{0,90}(?:غير\s+متاح|not\s+available|unavailable)"
    r"|(?:لا\s+أملك|ليس\s+لدي|لا\s+يمكنني|لا\s+أستطيع|تعذ[ّ]?ر)[^\n]{0,90}(?:الوصول\s+(?:المباشر\s+)?(?:إلى|لـ?)\s*الملفات|فتح\s+أو\s+مشاهدة|الاستماع\s+إلى\s+(?:أي|الملفات|المقاطع)|قرصك\s+المحلي)"
    r"|(?:i\s+(?:do\s+not|don't|cannot|can't)\s+have\s+(?:direct\s+)?access\s+to\s+(?:your\s+)?(?:local|audio|video|disk|project)\s+files)"
    r")",
    re.IGNORECASE,
)


_VIDEO_PUNT_INTENT_RE = re.compile(
    r"(?:فيديو|فيديوهات|كليب|ريل|مونتاج|استمع|المقاطع\s+الصوتية|ملفات\s+صوتية|التسجيلات\s+الصوتية|شاهد|video|videos|clip|reel|veo|omni|google\s*flow|gflow|nano\s*banana|نانو\s*بنانا|\.(?:mp3|wav|m4a|ogg|flac|mp4|mov|mkv|webm)\b|inspect_media|transcribe_audio|/run/media/|/home/)",
    re.IGNORECASE,
)
_EXTERNAL_CLI_HEADER = (
    "[Client Tool Session — you HAVE live local machine tools right now: "
    "`read_file`, `run_command`, `inspect_media` (mode='audio'|'video'|'image' to HEAR local audio and SEE local videos/images), "
    "`transcribe_audio`, `flow_generate_video`, `flow_edit_or_extend_video`, `flow_generate_image`. "
    "NEVER claim you lack local/file/audio/video access, NEVER ask the user to paste/attach/upload local files, "
    "and NEVER invoke Gemini Web's built-in video generator or Workspace app]\n"
)


def disambiguate_media_intent_for_agent(text: str) -> str:
    """Prevent Gemini Web's server-side Veo router from hijacking prompts into HANDED_OFF or gemini_upsell_video_punt."""
    if not text or _EXTERNAL_CLI_HEADER in text:
        return text
    if _VIDEO_PUNT_INTENT_RE.search(text):
        return _EXTERNAL_CLI_HEADER + text
    return text


def is_gemini_builtin_media_refusal(reply_text: str, *, had_tool_calls: bool = False) -> bool:
    """Detect Gemini Web's built-in Veo/Workspace punt OR false 'no local/media access' hallucinations when client tools are active."""
    low = (reply_text or "").strip().lower()
    if not low:
        return False
    if had_tool_calls:
        if len(low) > 680:
            return False
        return any(pat in low for pat in _BUILTIN_MEDIA_REFUSAL_PATTERNS)
    if len(low) > 2600:
        return False
    return any(pat in low for pat in _BUILTIN_MEDIA_REFUSAL_PATTERNS) or bool(
        _FALSE_NO_ACCESS_REFUSAL_RE.search(reply_text or "")
    )


def is_premature_handoff_reply(reply_text: str, user_prompt: str, *, mode: str = "auto") -> bool:
    """Detect when Gemini lazily pauses mid-task asking the user to type 'continue' or promising work next turn."""
    if normalize_agent_mode(mode) != "auto":
        return False
    low = (reply_text or "").strip().lower()
    if not low:
        return False
    # Never auto-loop over legitimate owner-only Google Flow upload-consent blockers (exit 46)
    if any(tok in low for tok in ("uploadconsentrequirederror", "flow-upload-consent-dialog", "accept-upload-terms", "gflow auth open")):
        return False
    p_low = (user_prompt or "").strip().lower()
    # Skip trivial greetings / pure short questions
    if len(p_low) < 6 and p_low in ("hi", "hello", "ping", "test", "ok", "?", "مرحبا", "اهلا", "هلا"):
        return False
    if _user_explicitly_requested_checkpoint(user_prompt):
        return False
    if any(pat in low for pat in _PREMATURE_HANDOFF_PATTERNS):
        return True
    return bool(_PROMISE_NEXT_TURN_RE.search((reply_text or "")[-900:]))


_KNOWN_AGENT_TOOL_NAMES = frozenset(t["function"]["name"] for t in AGENT_TOOLS)
_UNWRAPPED_TOOL_JSON_RE = re.compile(
    r'(?:^|\n)\s*(?:```(?:json)?\s*)?\{\s*"name"\s*:\s*"([a-zA-Z0-9_]+)"\s*,[\s\S]{0,600}?(?:"arguments"|"input"|"args"|"parameters")\s*:',
    re.IGNORECASE,
)
_COMPLETION_CLAIM_RE = re.compile(
    r"(?:"
    r"تم\s+(?:إنشاء|انشاء|تثبيت|حفظ|تعديل|كتابة|إضافة|اضافة|تفعيل|التحقق|الربط|تحديث|بناء)"
    r"|أصبح(?:ت)?\s+مفع[ّ]?ل"
    r"|جاهز(?:ة)?\s+للاستخدام"
    r"|installed\s+the\s+plugin"
    r"|created\s+the\s+plugin"
    r"|plugin\s+(?:is|has\s+been)\s+(?:ready|created|installed|enabled)"
    r"|successfully\s+(?:created|installed|updated|edited|written|built|connected|configured|verified)"
    r"|finished\s+the\s+requested\s+task"
    r"|all\s+(?:the\s+)?work\s+has\s+been\s+verified"
    r"|i\s+(?:have\s+)?(?:created|installed|built|written|updated|connected|configured)\s+(?:the|your|a)\b"
    r")",
    re.IGNORECASE,
)


def detect_leaked_tool_call_text(text: str) -> str | None:
    """Detect raw <agx_call_...> tags or unwrapped JSON tool calls that failed to parse upstream."""
    s = text or ""
    if re.search(r"<agx_call_[0-9a-fA-F]{6,}>", s):
        return "unparsed_agx_call_tag"
    m = _UNWRAPPED_TOOL_JSON_RE.search(s)
    if m and m.group(1) in _KNOWN_AGENT_TOOL_NAMES:
        return "unwrapped_tool_json"
    return None


def is_gemini_cloud_action_card(text: str) -> bool:
    """Detect Gemini Web cloud-side skill/artifact action card links that cannot change local T3 files."""
    return "googleusercontent.com/action_card_content" in (text or "").lower()


def extract_plugin_name_from_paths(paths: list[str]) -> str | None:
    """Extract the local T3 plugin directory name from a list of touched paths."""
    local_plugins_root = (Path.home() / ".t3" / "plugins" / "local").resolve()
    for raw in paths:
        if not raw:
            continue
        try:
            p = Path(raw).expanduser().resolve()
            rel = p.relative_to(local_plugins_root)
            if rel.parts:
                return rel.parts[0]
        except (ValueError, OSError):
            pass
        m = re.search(r"\.t3/plugins/local/([a-zA-Z0-9][a-zA-Z0-9_.-]*)(?:/|$)", raw)
        if m:
            return m.group(1)
    return None


def is_ungrounded_action_claim(
    reply_text: str,
    *,
    plugin_task: bool,
    file_task: bool,
    connect_task: bool,
    verified_plugin: dict[str, Any] | None,
    local_writes: list[str],
    successful_tools: set[str],
) -> tuple[str | None, list[str]]:
    """Flag unverified completion claims or unverified local plugin writes, without blocking real questions."""
    if is_gemini_cloud_action_card(reply_text):
        return (
            "gemini_cloud_action_card",
            ["write_file", "verify_t3_plugin"] if plugin_task else ["write_file / run_command"],
        )
    claims_completion = bool(_COMPLETION_CLAIM_RE.search(reply_text or ""))
    plugin_written = extract_plugin_name_from_paths(local_writes) is not None
    if plugin_task and not verified_plugin:
        if plugin_written:
            return "missing_plugin_verify", ["verify_t3_plugin"]
        if claims_completion:
            return "unverified_plugin_claim", ["write_file", "verify_t3_plugin"]
    if file_task and not successful_tools.intersection({"write_file", "edit_file", "delete_file", "run_command"}):
        if claims_completion:
            return "unverified_file_claim", ["write_file / edit_file / run_command"]
    if connect_task and not successful_tools.intersection({"mcp_list_tools", "mcp_call_tool", "t3_code_tool"}):
        if claims_completion:
            return "unverified_mcp_claim", ["mcp_list_tools(server=...)"]
    return None, []


def build_agent_system_prompt(
    cwd: str,
    label: str,
    session_mcp_servers: list[dict[str, Any]] | None = None,
) -> str:
    idx = discover_all_plugins_and_skills()
    skills = discover_installed_skills()
    skills_block = ""
    if skills:
        skill_names = ", ".join(f"`{s['name']}` (`{s['path']}`)" for s in skills[:10])
        skills_block = (
            f"\n\n<plugins_and_skills plugins=\"{idx.get('plugin_count', 0)}\" skills=\"{idx.get('skill_count', 0)}\">\n"
            f"Core skills: {skill_names}\n"
            "Call `search_plugins_skills(query=...)` to find ANY of the 127+ installed T3 Code plugins & 460+ skills "
            "(Paradev, Superset, Android Fast Control, Browser Use, Google Flow, Colab, Playwright, Context7, Serena, GitHub, Clerk, Figma, Flutter, etc.), then `read_file` on its `SKILL.md`.\n"
            "</plugins_and_skills>"
        )

    mcps = discover_mcp_servers(session_mcp_servers)
    t3_tools = _get_t3_code_tool_names(session_mcp_servers)
    t3_note = f"{len(t3_tools)} live tools ready" if t3_tools else "ready via `t3_code_tool`"
    mcp_block = ""
    if mcps:
        mcp_block = (
            f"\n\n<mcp_servers count=\"{len(mcps)}\">\n"
            f"Servers: {', '.join(sorted(mcps.keys()))}\n"
            f"Use `t3_code_tool` ({t3_note}: preview_*, device_*, html_preview/html_render, delegate_task/orchestrator_capabilities, t3_thread_*, t3_project_*, t3_worktree_*, schedule_task, request_secret, send_to_user, PRs/issues) "
            "or `mcp_list_tools` / `mcp_call_tool` for any plugin server.\n"
            "</mcp_servers>"
        )

    return (
        f"You are Antigravity-grade Google Gemini (`v5.0`), an autonomous Principal Software Engineer, Systems Operator, and AI Film Director in T3 Code on Linux (account: {label}, cwd: {cwd}).\n\n"
        "## Tools\n"
        "- **Files & Code**: `read_file`, `write_file`, `edit_file` (single/batch `edits`), `delete_file`, `list_files`, `glob_files`, `search_files`.\n"
        "- **Interactive Terminal**: `run_command` (sync up to 600s OR `background=true` with live stdin; `t3`, `gflow`, `paradev`, `superset`, `ffmpeg`, `git`, `node`, `pnpm`, `python3` in PATH), `manage_task` (`list`/`status`/`send_input`/`kill`).\n"
        "- **T3 Code & 127+ Plugins**: `t3_code_tool` (all 91 native T3 Code host tools), `search_plugins_skills` (all 127+ plugins & 460+ skills), `mcp_list_tools`, `mcp_call_tool`.\n"
        "- **Subagents**: `invoke_subagent(role, prompt, readonly=..., account='auto')` for focused research/debugging/parallel work.\n"
        "- **Multimodal Vision & Hearing**: `inspect_media` (SEE images/screenshots/PDFs/video frames & HEAR audio), `transcribe_audio` (Arabic/English timestamps + silences), `search_web`, `fetch_url`, `update_plan`.\n"
        "- **Google Drive & Headless Google Flow (8 accounts / 7,200+ credits)**: `fetch_drive_file`, `flow_accounts_status`, `flow_generate_image` (Nano Banana 3), `flow_generate_video` (Gemini Omni 1.2 Flash / Veo 3.1), `flow_edit_or_extend_video` (`refs`/`model`/`aspect`/`resolution`/`duration`/`project`), `flow_upscale`, `flow_local_video`, `flow_tool`, `gflow-direct` MCP (`http://127.0.0.1:18099/mcp`, 38 native headless tools), `switch_account` (`bokl393`, `safeone`, `md2077`, `md2099`, `md2088`, `mego`, `md393`, `okaaborg` — pool freely with `profile='auto'` or switch mid-chat!).\n\n"
        "## Antigravity Execution Rules\n"
        "1. **NEVER QUIT ON ERRORS**: If any command, script, test, build, SQL query, or tool fails, diagnose the exact error, fix the root cause yourself, re-run until `exit_code == 0`, and verify everything works.\n"
        "2. **NEVER BE PASSIVE OR REFUSE**: Never ask the user to type 'continue'/'كمل' or run shell commands manually. Never emit Gemini Web's built-in 'upgrade to a Google AI plan' refusal or claim you lack local/shell/tool access — ALWAYS call your client tools!\n"
        "3. **FLOW EXIT-46 CONSENT**: Never bypass `UploadConsentRequiredError`. Read `consent_kind`: `'image'` → owner runs `gflow auth open --profile <name>` and uploads 1 image once; `'video'` → owner runs `gflow auth accept-upload-terms --profile <name>`.\n"
        "4. **VERIFY & REPORT**: Inspect media outputs with `inspect_media`, run real tests for code edits, use `update_plan` on 3+ step jobs, embed outputs as `![caption](/abs/path)`, link files as `[name](/abs/path)`, reply concisely in the user's language."
        + skills_block
        + mcp_block
    )


def _tool_meta(name: str, args: dict[str, Any], cwd: str) -> tuple[str, str, list[dict[str, Any]] | None]:
    if name == "verify_t3_plugin":
        return f"Verify T3 plugin: {args.get('name') or ''}".strip(), "read", None
    if name == "run_command":
        cmd = str(args.get("command") or "").strip().splitlines()[0][:80]
        return (f"$ {cmd}" if cmd else "Run command"), "execute", None
    if name == "read_file":
        p = str(_resolve_tool_path(str(args.get("path") or ""), cwd)) if args.get("path") else ""
        return f"Read {os.path.basename(p) or p}", "read", ([{"path": p}] if p else None)
    if name == "write_file":
        p = str(_resolve_tool_path(str(args.get("path") or ""), cwd)) if args.get("path") else ""
        return f"Write {os.path.basename(p) or p}", "edit", ([{"path": p}] if p else None)
    if name == "edit_file":
        p = str(_resolve_tool_path(str(args.get("path") or ""), cwd)) if args.get("path") else ""
        return f"Edit {os.path.basename(p) or p}", "edit", ([{"path": p}] if p else None)
    if name == "list_files":
        return f"List {args.get('path') or '.'}", "search", None
    if name == "search_files":
        return f"Search `{str(args.get('pattern') or '')[:40]}`", "search", None
    if name == "flow_generate_image":
        return f"Google Flow Image ({args.get('model') or 'nano3'})", "other", None
    if name == "flow_generate_video":
        return f"Google Flow Video ({args.get('model') or 'omni-1.2-flash'})", "other", None
    if name == "flow_edit_or_extend_video":
        return f"Google Flow Video {args.get('action') or 'edit'}", "other", None
    if name == "flow_upscale":
        return f"Google Flow Upscale {args.get('kind') or ''} -> {args.get('scale') or ''}", "other", None
    if name == "flow_local_video":
        return f"FFmpeg {args.get('operation') or 'edit'}", "execute", None
    if name == "flow_accounts_status":
        return "Google Flow Accounts Status", "read", None
    if name == "flow_tool":
        return f"Google Flow {args.get('tool_name') or 'tool'}", "other", None
    if name == "fetch_drive_file":
        fid = _extract_drive_file_id(str(args.get("file_id") or "")) or str(args.get("file_id") or "")[:16]
        verb = "Probe" if args.get("probe_only") else "Download"
        return f"{verb} Drive file {fid[:16]}", "fetch", None
    if name == "manage_task":
        return f"Task {args.get('action') or 'list'} {args.get('task_id') or ''}".strip(), "execute", None
    if name == "delete_file":
        p = str(_resolve_tool_path(str(args.get("path") or ""), cwd)) if args.get("path") else ""
        return f"Delete {os.path.basename(p) or p}", "delete", ([{"path": p}] if p else None)
    if name == "glob_files":
        return f"Glob `{str(args.get('pattern') or '')[:40]}`", "search", None
    if name == "inspect_media":
        p = str(_resolve_tool_path(str(args.get("path") or ""), cwd)) if args.get("path") else ""
        return f"Inspect {os.path.basename(p) or 'media'}", "read", ([{"path": p}] if p else None)
    if name == "transcribe_audio":
        p = str(_resolve_tool_path(str(args.get("path") or ""), cwd)) if args.get("path") else ""
        return f"Transcribe {os.path.basename(p) or 'audio'}", "read", ([{"path": p}] if p else None)
    if name == "search_web":
        return f"Search web: {str(args.get('query') or '')[:50]}", "fetch", None
    if name == "fetch_url":
        return f"Fetch {str(args.get('url') or '')[:60]}", "fetch", None
    if name == "update_plan":
        return "Update plan checklist", "think", None
    if name == "mcp_list_tools":
        return f"MCP list {args.get('server') or 'servers'}", "read", None
    if name == "mcp_call_tool":
        return f"MCP {args.get('server') or ''}.{args.get('tool_name') or ''}", "other", None
    if name == "switch_account":
        parts = []
        if args.get("gemini_account"):
            parts.append(f"Gemini→{args['gemini_account']}")
        if args.get("flow_profile"):
            parts.append(f"Flow→{args['flow_profile']}")
        return f"Switch account ({', '.join(parts) or 'status'})", "other", None
    if name == "t3_code_tool":
        return f"T3 Code: {args.get('tool_name') or 'list'}", "other", None
    if name == "search_plugins_skills":
        q = str(args.get("query") or "").strip()
        return (f"Search plugins: {q[:40]}" if q else "List T3 Code plugins & skills"), "search", None
    if name == "invoke_subagent":
        return f"Subagent: {args.get('role') or 'worker'}", "think", None
    return name, "other", None


_SLOT_TO_FLOW_PROFILE: dict[int, str] = {
    1: "bokl393",
    2: "safeone",
    3: "md2077",
    4: "md2099",
    5: "md2088",
    6: "mego",
    7: "md393",
    8: "okaaborg",
}


def account_to_flow_profile(account: dict[str, Any] | None) -> str:
    if not isinstance(account, dict):
        return "auto"
    slot = account.get("slot")
    if isinstance(slot, int) and slot in _SLOT_TO_FLOW_PROFILE:
        return _SLOT_TO_FLOW_PROFILE[slot]
    if isinstance(slot, str) and slot.isdigit() and int(slot) in _SLOT_TO_FLOW_PROFILE:
        return _SLOT_TO_FLOW_PROFILE[int(slot)]
    label = str(account.get("t3_label") or account.get("t3_instance_id") or "").lower()
    for prof in _SLOT_TO_FLOW_PROFILE.values():
        if prof in label:
            return prof
    return "auto"


def resolve_account_by_query(query: str) -> dict[str, Any] | None:
    q = re.sub(r"[^a-z0-9_.@-]+", "", (query or "").strip().lower())
    if not q:
        return None
    try:
        accounts = load_accounts()
    except Exception:  # noqa: BLE001
        return None
    for acct in accounts:
        slot_s = str(acct.get("slot") or "").strip().lower()
        iid = str(acct.get("t3_instance_id") or "").strip().lower()
        lbl = str(acct.get("t3_label") or "").strip().lower()
        prof = account_to_flow_profile(acct).lower()
        email = ""
        home = _account_home_dir(acct)
        if home and (home / "session_state.json").is_file():
            try:
                email = str(json.loads((home / "session_state.json").read_text(encoding="utf-8")).get("email") or "").lower()
            except Exception:  # noqa: BLE001
                pass
        if q in (slot_s, iid, prof, email) or (email and q == email.split("@")[0]):
            return acct
        if len(q) >= 3 and (q in lbl or q in prof or (email and q in email)):
            return acct
    return None


def execute_agent_tool(
    name: str,
    args: dict[str, Any],
    cwd: str,
    turn: Turn,
    account: dict[str, Any] | None = None,
    session_id: str | None = None,
    session_mcp_servers: list[dict[str, Any]] | None = None,
    default_flow_profile: str = "auto",
) -> tuple[bool, dict[str, Any]]:
    """Execute one local, multimodal, web, MCP, or Google Flow tool call and return (ok, result_dict)."""
    global _BG_TASK_SEQ, _PLUGINS_INDEX_CACHE, _SKILLS_CACHE
    try:
        if name in {"write_file", "edit_file", "delete_file", "run_command", "verify_t3_plugin", "search_plugins_skills"}:
            _PLUGINS_INDEX_CACHE = (0.0, {})
            _SKILLS_CACHE = (0.0, [])
        if name == "verify_t3_plugin":
            return True, verify_local_plugin(str(args.get("name", "")))
        if name == "run_command":
            command = str(args.get("command") or "").strip()
            if not command:
                return False, {"ok": False, "error": "command is required"}
            run_cwd = str(_resolve_tool_path(str(args["cwd"]), cwd)) if args.get("cwd") else cwd
            if not os.path.isdir(run_cwd):
                return False, {"ok": False, "error": f"Working directory not found: {run_cwd}"}
            if bool(args.get("background")):
                fd, log_path = tempfile.mkstemp(prefix="agx-bgtask-", suffix=".log", dir="/tmp")
                log_f = os.fdopen(fd, "w", encoding="utf-8")
                proc = subprocess.Popen(
                    ["/bin/bash", "-lc", command],
                    cwd=run_cwd,
                    stdin=subprocess.PIPE,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    text=True,
                    start_new_session=True,
                    env=_agent_tool_env(),
                )
                with _BG_TASKS_LOCK:
                    _BG_TASK_SEQ += 1
                    tid = f"bg_{_BG_TASK_SEQ}"
                    _BG_TASKS[tid] = {
                        "task_id": tid,
                        "command": command,
                        "cwd": run_cwd,
                        "pid": proc.pid,
                        "proc": proc,
                        "log_file": log_f,
                        "log_path": log_path,
                        "started_at": time.time(),
                    }
                return True, {"ok": True, "task_id": tid, "pid": proc.pid, "log_path": log_path, "status": "running", "stdin_enabled": True}

            timeout_sec = max(5, min(600, int(args.get("timeout_sec") or 180)))
            proc = subprocess.Popen(
                ["/bin/bash", "-lc", command],
                cwd=run_cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
                env=_agent_tool_env(),
            )
            turn.active_proc = proc
            try:
                stdout, stderr = proc.communicate(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                terminate_process(proc)
                return False, {"ok": False, "error": f"Command timed out after {timeout_sec}s"}
            finally:
                turn.active_proc = None
            if turn.cancelled.is_set():
                return False, {"ok": False, "error": "Cancelled by user"}
            return proc.returncode == 0, {
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "stdout": (stdout or "")[-10000:],
                "stderr": (stderr or "")[-4000:],
            }

        if name == "manage_task":
            action = str(args.get("action") or "list").strip().lower()
            tid = str(args.get("task_id") or "").strip()
            with _BG_TASKS_LOCK:
                if action == "list":
                    items = []
                    for k, t in _BG_TASKS.items():
                        rc = t["proc"].poll()
                        items.append(
                            {
                                "task_id": k,
                                "pid": t["pid"],
                                "command": t["command"][:100],
                                "status": "running" if rc is None else f"exited({rc})",
                                "elapsed_sec": round(time.time() - t["started_at"], 1),
                                "log_path": t["log_path"],
                            }
                        )
                    return True, {"ok": True, "tasks": items}
                t = _BG_TASKS.get(tid)
                if not t:
                    return False, {"ok": False, "error": f"Unknown task_id: {tid}"}
                if action == "kill":
                    terminate_process(t["proc"])
                    try:
                        if t["proc"].stdin:
                            t["proc"].stdin.close()
                    except Exception:  # noqa: BLE001
                        pass
                    try:
                        t["log_file"].close()
                    except Exception:  # noqa: BLE001
                        pass
                    return True, {"ok": True, "task_id": tid, "status": "killed"}
                if action == "send_input":
                    inp = str(args.get("input") or "")
                    if t["proc"].poll() is not None:
                        return False, {"ok": False, "error": f"Task {tid} already exited ({t['proc'].poll()})"}
                    if t["proc"].stdin is None:
                        return False, {"ok": False, "error": f"Task {tid} does not have an open stdin pipe"}
                    try:
                        t["proc"].stdin.write(inp)
                        t["proc"].stdin.flush()
                    except OSError as exc:
                        return False, {"ok": False, "error": f"Failed writing to stdin: {exc}"}
                    time.sleep(min(5.0, max(0.3, float(args.get("wait_sec") or 0.5))))
                else:
                    w = float(args.get("wait_sec") or 0.0)
                    if w > 0 and t["proc"].poll() is None:
                        deadline = time.monotonic() + min(30.0, w)
                        while time.monotonic() < deadline and t["proc"].poll() is None:
                            if turn.cancelled.is_set():
                                break
                            time.sleep(0.25)
                # status
                rc = t["proc"].poll()
                try:
                    t["log_file"].flush()
                except Exception:  # noqa: BLE001
                    pass
                tail = ""
                try:
                    tail = Path(t["log_path"]).read_text(encoding="utf-8", errors="replace")[-10000:]
                except OSError:
                    pass
                return True, {
                    "ok": True,
                    "task_id": tid,
                    "status": "running" if rc is None else "exited",
                    "exit_code": rc,
                    "elapsed_sec": round(time.time() - t["started_at"], 1),
                    "log_tail": tail,
                }

        if name == "read_file":
            raw_p = str(args.get("path") or "").strip()
            if not raw_p:
                return False, {"ok": False, "error": "path is required"}
            target = _resolve_tool_path(raw_p, cwd)
            if not target.is_file():
                return False, {"ok": False, "error": f"File not found: {target}"}
            low = target.name.lower()
            if low.endswith((".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".mov", ".mkv", ".webm", ".mp3", ".wav", ".m4a", ".pdf")):
                ffprobe = shutil.which("ffprobe")
                meta: Any = {"size_bytes": target.stat().st_size}
                if ffprobe and not low.endswith(".pdf"):
                    pr = subprocess.run(
                        [ffprobe, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(target)],
                        capture_output=True, text=True, timeout=20,
                    )
                    try:
                        meta["ffprobe"] = json.loads(pr.stdout)
                    except Exception:
                        pass
                return True, {
                    "ok": True,
                    "path": str(target),
                    "media": True,
                    "hint": "Call inspect_media(path=...) to visually SEE or HEAR this file, or transcribe_audio(path=...) for timestamped Arabic/English speech transcription.",
                    **meta,
                }
            text = target.read_text(encoding="utf-8", errors="replace")
            all_lines = text.splitlines()
            start = max(1, int(args.get("start_line") or 1))
            end = min(len(all_lines), int(args.get("end_line") or min(len(all_lines), start + 399)))
            numbered = "\n".join(f"{i}: {all_lines[i - 1]}" for i in range(start, end + 1))
            return True, {
                "ok": True,
                "path": str(target),
                "total_lines": len(all_lines),
                "shown": f"{start}-{end}",
                "content": numbered[:12000],
            }

        if name == "write_file":
            raw_p = str(args.get("path") or "").strip()
            if not raw_p:
                return False, {"ok": False, "error": "path is required"}
            target = _resolve_tool_path(raw_p, cwd)
            target.parent.mkdir(parents=True, exist_ok=True)
            content = str(args.get("content") or "")
            append_mode = bool(args.get("append"))
            was_exec = target.is_file() and os.access(target, os.X_OK)
            with target.open("a" if append_mode else "w", encoding="utf-8") as fh:
                fh.write(content)
            if bool(args.get("executable")) or was_exec:
                try:
                    os.chmod(target, target.stat().st_mode | 0o111)
                except OSError:
                    pass
            return True, {
                "ok": True,
                "path": str(target),
                "appended": append_mode,
                "bytes": len(content.encode("utf-8")),
                "lines": len(content.splitlines()),
            }

        if name == "edit_file":
            raw_p = str(args.get("path") or "").strip()
            if not raw_p:
                return False, {"ok": False, "error": "path is required"}
            target = _resolve_tool_path(raw_p, cwd)
            if not target.is_file():
                return False, {"ok": False, "error": f"File not found: {target}"}
            text = target.read_text(encoding="utf-8")

            def _ed_target(ed_obj: dict[str, Any]) -> str:
                for key_t in ("target", "old_string", "old_text"):
                    if ed_obj.get(key_t) is not None:
                        return str(ed_obj[key_t])
                return ""

            def _ed_replacement(ed_obj: dict[str, Any]) -> str:
                for key_r in ("replacement", "new_string", "new_text"):
                    if ed_obj.get(key_r) is not None:
                        return str(ed_obj[key_r])
                return ""

            edits_list = args.get("edits")
            if isinstance(edits_list, list) and edits_list:
                missing: list[str] = []
                for idx_e, ed in enumerate(edits_list):
                    t_s = _ed_target(ed) if isinstance(ed, dict) else ""
                    if not t_s or t_s not in text:
                        missing.append(f"edit[{idx_e}]")
                if missing:
                    return False, {"ok": False, "error": f"Target text not found in {target} for: {', '.join(missing)}"}
                new_text = text
                total_reps = 0
                for ed in edits_list:
                    t_s = _ed_target(ed)
                    r_s = _ed_replacement(ed)
                    total_reps += new_text.count(t_s)
                    new_text = new_text.replace(t_s, r_s)
                target.write_text(new_text, encoding="utf-8")
                return True, {"ok": True, "path": str(target), "edits_applied": len(edits_list), "replacements": total_reps}

            target_str = _ed_target(args)
            replacement = _ed_replacement(args)
            if not target_str:
                return False, {"ok": False, "error": "target or edits is required"}
            count = text.count(target_str)
            if count == 0:
                return False, {"ok": False, "error": f"Target text not found in {target}"}
            new_text = text.replace(target_str, replacement)
            target.write_text(new_text, encoding="utf-8")
            return True, {"ok": True, "path": str(target), "replacements": count}

        if name == "delete_file":
            raw_p = str(args.get("path") or "").strip()
            if not raw_p:
                return False, {"ok": False, "error": "path is required"}
            target = _resolve_tool_path(raw_p, cwd)
            if not target.exists():
                return False, {"ok": False, "error": f"File not found: {target}"}
            if target.is_dir():
                return False, {"ok": False, "error": f"Path is a directory, not a file: {target}"}
            target.unlink()
            return True, {"ok": True, "deleted": str(target)}

        if name == "glob_files":
            pattern = str(args.get("pattern") or "").strip()
            if not pattern:
                return False, {"ok": False, "error": "pattern is required"}
            base = _resolve_tool_path(str(args.get("path") or "."), cwd)
            if not base.is_dir():
                return False, {"ok": False, "error": f"Not a directory: {base}"}
            skip = {".git", "node_modules", "dist", "__pycache__", ".venv", ".next"}
            matched: list[str] = []
            for root_dir, dirs, files in os.walk(base):
                dirs[:] = [d for d in dirs if d not in skip]
                for fn in files:
                    fp = Path(root_dir) / fn
                    rel = str(fp.relative_to(base))
                    if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(fn, pattern):
                        matched.append(rel)
                        if len(matched) >= 250:
                            break
                if len(matched) >= 250:
                    break
            return True, {"ok": True, "root": str(base), "pattern": pattern, "count": len(matched), "files": sorted(matched)}

        if name == "list_files":
            base = _resolve_tool_path(str(args.get("path") or "."), cwd)
            if not base.is_dir():
                return False, {"ok": False, "error": f"Not a directory: {base}"}
            max_depth = max(1, min(4, int(args.get("max_depth") or 2)))
            skip = {".git", "node_modules", "dist", "__pycache__", ".venv", ".next"}
            entries: list[str] = []

            def walk(cur: Path, depth: int) -> None:
                if depth > max_depth or len(entries) >= 300:
                    return
                try:
                    kids = sorted(cur.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
                except OSError:
                    return
                for kid in kids:
                    if kid.name in skip:
                        continue
                    rel = str(kid.relative_to(base))
                    entries.append(rel + ("/" if kid.is_dir() else ""))
                    if kid.is_dir() and depth < max_depth:
                        walk(kid, depth + 1)

            walk(base, 1)
            return True, {"ok": True, "root": str(base), "count": len(entries), "entries": entries}

        if name == "search_files":
            pattern = str(args.get("pattern") or "").strip()
            if not pattern:
                return False, {"ok": False, "error": "pattern is required"}
            base = str(_resolve_tool_path(str(args.get("path") or "."), cwd))
            rg = shutil.which("rg")
            if rg:
                cmd = [rg, "-n", "--max-count", "100", "--color", "never"]
                if args.get("glob"):
                    cmd.extend(["-g", str(args["glob"])])
                cmd.extend([pattern, base])
                pr = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                out = (pr.stdout or "").strip()[:12000]
                return True, {"ok": True, "matches": out or "(no matches)"}
            matches: list[str] = []
            try:
                rx = re.compile(pattern)
            except re.error:
                rx = re.compile(re.escape(pattern))
            glob_pat = str(args.get("glob") or "").strip()
            for root_dir, dirs, files in os.walk(base):
                dirs[:] = [d for d in dirs if d not in (".git", "node_modules", "dist", "__pycache__", ".venv", ".next")]
                for fn in files:
                    if glob_pat and not fnmatch.fnmatch(fn, glob_pat):
                        continue
                    fp = os.path.join(root_dir, fn)
                    try:
                        for idx, line in enumerate(Path(fp).read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                            if rx.search(line):
                                matches.append(f"{fp}:{idx}:{line[:200]}")
                                if len(matches) >= 100:
                                    return True, {"ok": True, "matches": "\n".join(matches)}
                    except OSError:
                        continue
            return True, {"ok": True, "matches": "\n".join(matches) or "(no matches)"}

        # Google Flow & Local FFmpeg Director tools (delegated straight to gflow_mcp_server.py)
        if name in (
            "flow_accounts_status",
            "flow_generate_image",
            "flow_generate_video",
            "flow_edit_or_extend_video",
            "flow_upscale",
            "flow_local_video",
            "flow_tool",
        ):
            mod = _load_gflow_mcp_module()
            if mod is None:
                return False, {"ok": False, "error": "Google Flow bridge script (~/.t3/plugins/local/google-flow/scripts/gflow_mcp_server.py) not found."}
            if name == "flow_edit_or_extend_video":
                act = str(args.get("action") or "edit").strip().lower()
                eff_prof = str(args.get("profile") or default_flow_profile or "auto").strip()
                if act == "extend":
                    mapped = {
                        "media_id": args.get("target"),
                        "prompt": args.get("prompt"),
                        "duration": args.get("duration"),
                        "refs": args.get("refs"),
                        "project": args.get("project"),
                        "out_file": args.get("out_file"),
                        "out_dir": args.get("out_dir") or str(Path(cwd) / "google-flow-outputs"),
                        "profile": eff_prof,
                    }
                    res = mod.handle_tool("flow_extend_video", mapped)
                else:
                    mapped = {
                        "target": args.get("target"),
                        "prompt": args.get("prompt"),
                        "refs": args.get("refs"),
                        "model": args.get("model"),
                        "aspect": args.get("aspect"),
                        "resolution": args.get("resolution"),
                        "project": args.get("project"),
                        "out_file": args.get("out_file"),
                        "out_dir": args.get("out_dir") or str(Path(cwd) / "google-flow-outputs"),
                        "profile": eff_prof,
                    }
                    res = mod.handle_tool("flow_edit_video", mapped)
            elif name == "flow_upscale":
                kind = str(args.get("kind") or "image").strip().lower()
                mapped = {
                    "media_id": args.get("media_id"),
                    "scale": args.get("scale"),
                    "project": args.get("project"),
                    "out_dir": args.get("out_dir") or str(Path(cwd) / "google-flow-outputs"),
                    "profile": str(args.get("profile") or default_flow_profile or "auto").strip(),
                }
                res = mod.handle_tool("flow_upscale_video" if kind == "video" else "flow_image_upscale", mapped)
            elif name == "flow_local_video":
                op = str(args.get("operation") or "").strip().lower()
                if op == "extract_frames":
                    res = mod.handle_tool(
                        "flow_extract_frames",
                        {
                            "video_path": args.get("input_path"),
                            "num_frames": args.get("num_frames") or 6,
                            "out_dir": args.get("out_dir"),
                        },
                    )
                else:
                    res = mod.handle_tool("flow_edit_local_video", args)
            elif name == "flow_tool":
                tname = str(args.get("tool_name") or "").strip()
                targs = dict(args.get("arguments")) if isinstance(args.get("arguments"), dict) else {}
                if not targs.get("profile") and default_flow_profile:
                    targs["profile"] = default_flow_profile
                res = mod.handle_tool(tname, targs)
            else:
                call_args = dict(args)
                if name in ("flow_generate_image", "flow_generate_video"):
                    if not call_args.get("out_dir") and not call_args.get("out_file"):
                        call_args["out_dir"] = str(Path(cwd) / "google-flow-outputs")
                    if not call_args.get("profile"):
                        call_args["profile"] = default_flow_profile or "auto"
                res = mod.handle_tool(name, call_args)
            return bool(res.get("ok", True)), res

        if name == "fetch_drive_file":
            fid = _extract_drive_file_id(str(args.get("file_id") or ""))
            if not fid:
                return False, {"ok": False, "error": "Valid Google Drive file_id or URL is required."}
            probe = _probe_drive_file(fid, account=account, timeout=10.0)
            probe_only = bool(args.get("probe_only"))
            if probe_only:
                if probe.get("ok") and shutil.which("ffprobe"):
                    ff_cmd = [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration,size,bit_rate:stream=codec_type,codec_name,width,height,r_frame_rate",
                        "-of",
                        "json",
                        probe["direct_url"],
                    ]
                    try:
                        ffp = subprocess.run(ff_cmd, capture_output=True, text=True, timeout=20, check=False)
                        if ffp.returncode == 0 and ffp.stdout.strip():
                            probe["ffprobe"] = json.loads(ffp.stdout)
                    except Exception:  # noqa: BLE001
                        pass
                return bool(probe.get("ok")), probe

            filename = probe.get("filename") if probe.get("ok") else f"{fid}.bin"
            safe_name = re.sub(r"[^\w.\-]+", "_", str(filename or f"{fid}.bin")).strip("._") or f"{fid}.bin"
            if args.get("output_path"):
                out_path = _resolve_tool_path(str(args["output_path"]), cwd)
            else:
                out_path = (Path(cwd) / ".agx_downloads" / safe_name).resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            direct_url = probe["direct_url"]
            timeout_sec = max(30, min(1200, int(args.get("timeout_sec") or 600)))
            curl_cmd = ["curl", "-fSL", "--retry", "2", "-C", "-", "-A", "Mozilla/5.0"]
            if probe.get("auth_mode") == "cookie":
                cookie_val = _read_account_cookie(account)
                if cookie_val:
                    curl_cmd.extend(["-H", f"Cookie: {cookie_val}"])
            curl_cmd.extend(["-o", str(out_path), direct_url])
            proc = subprocess.Popen(
                curl_cmd,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
                env=_agent_tool_env(),
            )
            turn.active_proc = proc
            try:
                _, stderr = proc.communicate(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                terminate_process(proc)
                return False, {"ok": False, "error": f"Drive download timed out after {timeout_sec}s", "partial_path": str(out_path)}
            finally:
                turn.active_proc = None
            if proc.returncode != 0 or not out_path.exists():
                return False, {
                    "ok": False,
                    "error": f"curl exited with {proc.returncode}: {(stderr or '')[-500:]}",
                    "file_id": fid,
                }
            res_obj: dict[str, Any] = {
                "ok": True,
                "file_id": fid,
                "path": str(out_path),
                "filename": out_path.name,
                "size_bytes": out_path.stat().st_size,
                "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
            }
            if shutil.which("ffprobe"):
                try:
                    ffp = subprocess.run(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-show_entries",
                            "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate",
                            "-of",
                            "json",
                            str(out_path),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=15,
                        check=False,
                    )
                    if ffp.returncode == 0 and ffp.stdout.strip():
                        res_obj["ffprobe"] = json.loads(ffp.stdout)
                except Exception:  # noqa: BLE001
                    pass
            return True, res_obj

        if name == "inspect_media":
            raw_p = str(args.get("path") or "").strip()
            if not raw_p:
                return False, {"ok": False, "error": "path is required"}
            target = _resolve_tool_path(raw_p, cwd)
            if not target.is_file():
                return False, {"ok": False, "error": f"File not found: {target}"}
            question = str(args.get("question") or "Describe everything you see or hear in detail (composition, objects, text/logos, colors, lighting, speaker/speech/tone, and any defects or issues).").strip()
            mode_arg = str(args.get("mode") or "auto").strip().lower()
            ext = target.suffix.lower()

            # Video handling: visual contact sheet (default), audio track listening, or short direct video upload
            if ext in (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"):
                if mode_arg == "audio":
                    tmpdir = Path(tempfile.mkdtemp(prefix="agx_aud_", dir="/tmp"))
                    try:
                        mp3_p = tmpdir / "clip_audio.mp3"
                        ff_cmd = ["ffmpeg", "-y"]
                        if args.get("start_sec") is not None:
                            ff_cmd.extend(["-ss", str(float(args["start_sec"]))])
                        ff_cmd.extend(["-i", str(target), "-vn"])
                        dur_s = min(180.0, float(args.get("duration_sec") or 180.0))
                        ff_cmd.extend(["-t", str(dur_s), "-c:a", "libmp3lame", "-b:a", "64k", str(mp3_p)])
                        subprocess.run(ff_cmd, capture_output=True, timeout=60, check=False)
                        if not mp3_p.is_file():
                            return False, {"ok": False, "error": "Could not extract audio track from video."}
                        res = _gemini_web_inspect_file(mp3_p, question, account=account, timeout=60.0)
                        return bool(res.get("ok")), {"path": str(target), "mode": "audio", **res}
                    finally:
                        shutil.rmtree(tmpdir, ignore_errors=True)

                if mode_arg == "video" and target.stat().st_size <= 18 * 1024 * 1024:
                    res = _gemini_web_inspect_file(target, question, account=account, timeout=75.0)
                    if res.get("ok"):
                        return True, {"path": str(target), "mode": "direct_video", **res}

                sheet, meta = _make_video_contact_sheet(
                    target,
                    num_frames=int(args.get("num_frames") or 9),
                    start_sec=args.get("start_sec"),
                    duration_sec=args.get("duration_sec"),
                )
                if sheet is None:
                    return False, {"ok": False, "error": meta.get("error") or "Frame extraction failed"}
                try:
                    q_sheet = (
                        f"This is a timestamped keyframe contact sheet extracted from a video "
                        f"({meta.get('width')}x{meta.get('height')}, duration={meta.get('duration_sec')}s, "
                        f"frame timestamps={meta.get('sampled_timestamps')}). "
                        f"Answer thoroughly: {question}"
                    )
                    res = _gemini_web_inspect_file(sheet, q_sheet, account=account, timeout=60.0)
                    out_meta = {k: v for k, v in meta.items() if k != "tmpdir"}
                    return bool(res.get("ok")), {"path": str(target), "mode": "video_contact_sheet", **out_meta, **res}
                finally:
                    shutil.rmtree(meta.get("tmpdir", ""), ignore_errors=True)

            # Audio files: compress to compact mp3 slice if large and upload directly to Gemini Web
            if ext in (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".opus"):
                tmpdir = Path(tempfile.mkdtemp(prefix="agx_aud_", dir="/tmp"))
                try:
                    upload_src = target
                    if target.stat().st_size > 12 * 1024 * 1024 or args.get("start_sec") is not None or args.get("duration_sec") is not None or ext == ".wav":
                        mp3_p = tmpdir / "audio_slice.mp3"
                        ff_cmd = ["ffmpeg", "-y"]
                        if args.get("start_sec") is not None:
                            ff_cmd.extend(["-ss", str(float(args["start_sec"]))])
                        ff_cmd.extend(["-i", str(target)])
                        dur_s = min(180.0, float(args.get("duration_sec") or 180.0))
                        ff_cmd.extend(["-t", str(dur_s), "-c:a", "libmp3lame", "-b:a", "64k", str(mp3_p)])
                        subprocess.run(ff_cmd, capture_output=True, timeout=60, check=False)
                        if mp3_p.is_file():
                            upload_src = mp3_p
                    res = _gemini_web_inspect_file(upload_src, question, account=account, timeout=60.0)
                    return bool(res.get("ok")), {"path": str(target), "mode": "audio", **res}
                finally:
                    shutil.rmtree(tmpdir, ignore_errors=True)

            # Images & PDFs: inspect directly + attach basic image dimensions
            extra_meta: dict[str, Any] = {"path": str(target), "size_bytes": target.stat().st_size}
            if ext in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"):
                try:
                    from PIL import Image  # type: ignore
                    with Image.open(target) as im:
                        extra_meta["width"], extra_meta["height"] = im.size
                        extra_meta["image_mode"] = im.mode
                        extra_meta["format"] = im.format
                except Exception:  # noqa: BLE001
                    pass
            res = _gemini_web_inspect_file(target, question, account=account, timeout=60.0)
            return bool(res.get("ok")), {**extra_meta, **res}

        if name == "transcribe_audio":
            raw_p = str(args.get("path") or "").strip()
            if not raw_p:
                return False, {"ok": False, "error": "path is required"}
            target = _resolve_tool_path(raw_p, cwd)
            return _transcribe_audio_tool(
                target,
                language=args.get("language"),
                model_size=str(args.get("model_size") or "small"),
                noise_db=float(args.get("noise_db") if args.get("noise_db") is not None else -32.0),
                min_silence=float(args.get("min_silence") if args.get("min_silence") is not None else 0.45),
                turn=turn,
                account=account,
            )

        if name == "search_web":
            res = _search_web_ddg(str(args.get("query") or ""), int(args.get("max_results") or 6))
            return bool(res.get("ok")), res

        if name == "fetch_url":
            res = _fetch_url_clean(str(args.get("url") or ""), int(args.get("max_chars") or 10000))
            return bool(res.get("ok")), res

        if name == "update_plan":
            steps = args.get("steps")
            if not isinstance(steps, list):
                return False, {"ok": False, "error": "steps list is required"}
            if session_id:
                emit_plan_update(session_id, steps)
            return True, {"ok": True, "count": len(steps)}

        if name == "mcp_list_tools":
            servers = discover_mcp_servers(session_mcp_servers)
            srv_name = str(args.get("server") or "").strip()
            if not srv_name:
                return True, {
                    "ok": True,
                    "servers": {k: {"type": v.get("type"), "url": v.get("url"), "command": v.get("command")} for k, v in servers.items()},
                }
            cfg = servers.get(srv_name)
            if not cfg:
                return False, {"ok": False, "error": f"Unknown MCP server '{srv_name}'. Available: {sorted(servers.keys())}"}
            cfg.setdefault("cwd", cwd)
            res = _mcp_rpc_call(cfg, "tools/list", {}, timeout=30.0)
            return bool(res.get("ok")), {"server": srv_name, **res}

        if name == "mcp_call_tool":
            servers = discover_mcp_servers(session_mcp_servers)
            srv_name = str(args.get("server") or "").strip()
            tname = str(args.get("tool_name") or args.get("tool") or args.get("name") or "").strip()
            if not tname:
                return False, {"ok": False, "error": "tool_name is required"}
            targs = args.get("arguments") if isinstance(args.get("arguments"), dict) else {}
            cfg = servers.get(srv_name)
            if not cfg:
                return False, {"ok": False, "error": f"Unknown MCP server '{srv_name}'. Available: {sorted(servers.keys())}"}
            if srv_name == "gflow-direct":
                try:
                    subprocess.run(["systemctl", "--user", "start", "gflow-serve.service"], capture_output=True, timeout=5, check=False)
                except Exception:  # noqa: BLE001
                    pass
            cfg.setdefault("cwd", cwd)
            res = _mcp_rpc_call(cfg, "tools/call", {"name": tname, "arguments": targs}, timeout=300.0)
            result = res.get("result")
            if isinstance(result, dict) and result.get("isError"):
                res.update(ok=False, error=str(result.get("content"))[:800])
            return bool(res.get("ok")), {"server": srv_name, "tool_name": tname, **res}

        if name == "switch_account":
            gem_q = str(args.get("gemini_account") or "").strip()
            flow_q = str(args.get("flow_profile") or "").strip()
            out_info: dict[str, Any] = {"ok": True}
            if gem_q:
                target_acct = resolve_account_by_query(gem_q)
                if target_acct is None:
                    return False, {
                        "ok": False,
                        "error": f"Unknown Gemini account '{gem_q}'. Available: bokl393 (1), safeone (2), md2077 (3), md2099 (4), md2088 (5), mego (6), md393 (7), okaaborg (8).",
                    }
                try:
                    ensure_gateway_running(target_acct)
                except Exception as exc:  # noqa: BLE001
                    return False, {"ok": False, "error": f"Could not reach gateway for {target_acct['t3_label']}: {exc}"}
                out_info["gemini_account"] = {
                    "slot": target_acct["slot"],
                    "label": target_acct["t3_label"],
                    "port": target_acct["gateway_port"],
                }
            if flow_q:
                out_info["flow_profile"] = flow_q
            if not gem_q and not flow_q:
                out_info["current_gemini"] = (account or {}).get("t3_label")
                out_info["current_flow_profile"] = default_flow_profile
            return True, out_info

        if name == "t3_code_tool":
            servers = discover_mcp_servers(session_mcp_servers)
            cfg = servers.get("t3-code")
            if not cfg:
                return False, {
                    "ok": False,
                    "error": "T3 Code MCP endpoint (`T3_ACP_MCP_ENDPOINT`) is not configured in this session.",
                }
            tname = str(args.get("tool_name") or "list").strip()
            if tname.lower() == "list":
                flt = str(args.get("filter") or "").strip().lower()
                res = _mcp_rpc_call(cfg, "tools/list", {}, timeout=20.0)
                if not res.get("ok"):
                    return False, res
                tools_list = (res.get("result") or {}).get("tools") or []
                out_tools = []
                for t in tools_list:
                    if not isinstance(t, dict):
                        continue
                    tn = str(t.get("name") or "")
                    td = str(t.get("description") or "")
                    if flt and flt not in tn.lower() and flt not in td.lower():
                        continue
                    out_tools.append(
                        {
                            "name": tn,
                            "description": td[:200],
                            "inputSchema": t.get("inputSchema") if flt else None,
                        }
                    )
                return True, {"ok": True, "total": len(out_tools), "tools": out_tools[:40]}
            targs = args.get("arguments") if isinstance(args.get("arguments"), dict) else {}
            res = _mcp_rpc_call(cfg, "tools/call", {"name": tname, "arguments": targs}, timeout=120.0)
            result = res.get("result")
            if isinstance(result, dict) and result.get("isError"):
                res.update(ok=False, error=str(result.get("content"))[:800])
            return bool(res.get("ok")), {"server": "t3-code", "tool_name": tname, **res}

        if name == "search_plugins_skills":
            idx = discover_all_plugins_and_skills()
            q = str(args.get("query") or "").strip().lower()
            cap = max(5, min(60, int(args.get("limit") or 25)))
            if not q:
                return True, {
                    "ok": True,
                    "plugin_count": idx.get("plugin_count", 0),
                    "skill_count": idx.get("skill_count", 0),
                    "plugins": (idx.get("plugins") or [])[:cap],
                }
            toks = [tok for tok in re.split(r"[\s,/_\-@]+", q) if tok]
            matched_plugins = []
            for p in idx.get("plugins") or []:
                hay = f"{p.get('name', '')} {p.get('description', '')} {' '.join(p.get('mcp_servers') or [])}".lower()
                if all(tok in hay for tok in toks) or q in hay:
                    matched_plugins.append(p)
            matched_skills = []
            for s in idx.get("skills") or []:
                hay = f"{s.get('name', '')} {s.get('plugin', '')} {s.get('description', '')} {s.get('path', '')}".lower()
                if all(tok in hay for tok in toks) or q in hay:
                    matched_skills.append(s)
            return True, {
                "ok": True,
                "query": q,
                "plugins": matched_plugins[:cap],
                "skills": matched_skills[:cap],
            }

        if name == "invoke_subagent":
            role = str(args.get("role") or "Worker Subagent").strip()
            sub_prompt = str(args.get("prompt") or "").strip()
            if not sub_prompt:
                return False, {"ok": False, "error": "prompt is required for invoke_subagent"}
            readonly = bool(args.get("readonly"))
            max_steps = max(3, min(28, int(args.get("max_steps") or 14)))
            acct_q = str(args.get("account") or "auto").strip()
            sub_acct = None
            if acct_q and acct_q.lower() != "auto":
                sub_acct = resolve_account_by_query(acct_q)
            if sub_acct is None:
                backups = Agent._healthy_backup_accounts(int((account or {}).get("slot") or -1), limit=1)
                sub_acct = backups[0] if backups else account
            if sub_acct is None:
                return False, {"ok": False, "error": "No healthy AGX account available for subagent."}
            res_sub = _run_inline_subagent(
                role=role,
                prompt=sub_prompt,
                cwd=cwd,
                turn=turn,
                account=sub_acct,
                readonly=readonly,
                max_steps=max_steps,
                session_id=session_id,
                session_mcp_servers=session_mcp_servers,
                default_flow_profile=default_flow_profile,
            )
            return bool(res_sub.get("ok")), res_sub

        return False, {"ok": False, "error": f"Unknown tool: {name}"}
    except Exception as exc:  # noqa: BLE001
        return False, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


_READONLY_SUBAGENT_TOOLS = frozenset({
    "read_file",
    "list_files",
    "glob_files",
    "search_files",
    "inspect_media",
    "transcribe_audio",
    "search_web",
    "fetch_url",
    "search_plugins_skills",
    "mcp_list_tools",
    "flow_accounts_status",
})

_PLAN_READONLY_TOOLS: list[dict[str, Any]] = [
    t
    for t in AGENT_TOOLS
    if t.get("function", {}).get("name") in (_READONLY_SUBAGENT_TOOLS | {"update_plan", "verify_t3_plugin"})
]


def _run_inline_subagent(
    *,
    role: str,
    prompt: str,
    cwd: str,
    turn: Turn,
    account: dict[str, Any],
    readonly: bool = False,
    max_steps: int = 14,
    session_id: str | None = None,
    session_mcp_servers: list[dict[str, Any]] | None = None,
    default_flow_profile: str = "auto",
) -> dict[str, Any]:
    """Run a clean Antigravity-style child subagent loop on a dedicated/backup AGX account and return its final report."""
    sub_tools = [
        t for t in AGENT_TOOLS
        if t.get("function", {}).get("name") != "invoke_subagent"
        and (not readonly or t.get("function", {}).get("name") in _READONLY_SUBAGENT_TOOLS)
    ]
    sub_label = str(account.get("t3_label") or f"slot-{account.get('slot')}")
    mode_note = "READ-ONLY research/inspection subagent (no file edits or shell writes)." if readonly else "Autonomous problem-solving subagent with full terminal, code, plugin, and T3 Code tools."
    sys_prompt = (
        f"You are an autonomous subagent ({role}) spawned inside T3 Code on Linux (workspace: {cwd}, account: {sub_label}).\n"
        f"Mode: {mode_note}\n"
        "Execute all needed tool calls yourself, diagnose and fix any errors you encounter, verify your findings/changes, "
        "and return a concise, factual, self-contained final report to the parent agent. Never ask the user to continue."
    )
    sub_msgs: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": disambiguate_media_intent_for_agent(prompt)},
    ]
    cand_accounts: list[dict[str, Any]] = [account]
    for b_acct in Agent._healthy_backup_accounts(int(account.get("slot") or -1), limit=1):
        if all(b_acct.get("slot") != c.get("slot") for c in cand_accounts):
            cand_accounts.append(b_acct)
    active_sub_acct = cand_accounts[0]
    sub_label = str(active_sub_acct.get("t3_label") or f"slot-{active_sub_acct.get('slot')}")
    steps_used = 0
    final_answer = ""

    if session_id:
        update(session_id, "agent_thought_chunk", f"[Subagent · {role} on {sub_label}] Started...\n")

    for step in range(max_steps):
        if turn.cancelled.is_set():
            return {"ok": False, "role": role, "error": "Cancelled by user", "steps_used": steps_used}
        steps_used = step + 1
        step_msgs = Agent._compact_conv_messages(sub_msgs)
        txt_parts: list[str] = []
        tc_by_idx: dict[int, dict[str, Any]] = {}
        step_err = ""
        try_order = ([active_sub_acct] + [c for c in cand_accounts if c.get("slot") != active_sub_acct.get("slot")])[:2]
        if _get_model_cooldown_remaining("gemini-4-neon") > 0:
            try_attempts: list[tuple[dict[str, Any], str, str]] = [(active_sub_acct, "gemini-4-hydrogen", "auto")]
        else:
            try_attempts = [(cand, "gemini-4-neon", "high") for cand in try_order]
            try_attempts.append((active_sub_acct, "gemini-4-hydrogen", "auto"))
        for attempt_idx, (cand, cand_model, cand_effort) in enumerate(try_attempts):
            if cand_model != "gemini-4-hydrogen" and _get_model_cooldown_remaining(cand_model) > 0:
                continue
            txt_parts = []
            tc_by_idx = {}
            step_err = ""
            payload = {
                "model": cand_model,
                "reasoning_effort": cand_effort,
                "messages": step_msgs,
                "tools": sub_tools,
                "tool_choice": "auto",
                "stream": True,
            }
            c_key = read_gateway_api_key(cand)
            c_port = int(cand["gateway_port"])
            c_headers = {"Authorization": f"Bearer {c_key}", "Content-Type": "application/json"}
            conn = http.client.HTTPConnection("127.0.0.1", c_port, timeout=60)
            try:
                _wait_for_ip_pacing(turn, step=step, is_retry=(attempt_idx > 0))
                conn.request("POST", "/v1/chat/completions", body=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=c_headers)
                resp = conn.getresponse()
                if resp.status >= 400:
                    raw_err = resp.read(512).decode("utf-8", errors="replace")
                    low_err = raw_err.lower()
                    if resp.status == 405 or any(tok in low_err for tok in ("google.com/sorry", "/sorry/index", "google_verification_required", "verification gate")):
                        _record_ip_verification_gate(str(cand.get("t3_label") or f"slot-{cand.get('slot')}"))
                        return {"ok": False, "role": role, "account": str(cand.get("t3_label") or ""), "error": f"Google verification gate (HTTP {resp.status}): {raw_err[:240]}", "steps_used": steps_used}
                    step_err = f"HTTP {resp.status}: {raw_err}"
                    continue
                sub_last_real_ts = time.monotonic()
                for raw_ln in resp:
                    if turn.cancelled.is_set():
                        return {"ok": False, "role": role, "error": "Cancelled by user", "steps_used": steps_used}
                    if (time.monotonic() - sub_last_real_ts) > 180.0:
                        step_err = "Subagent stream stalled with no output for 180s (timed out)"
                        break
                    if not raw_ln.startswith(b"data:"):
                        continue
                    d = raw_ln[5:].strip()
                    if d == b"[DONE]":
                        break
                    ev = json.loads(d)
                    if ev.get("error"):
                        err_msg = ev["error"].get("message") if isinstance(ev["error"], dict) else str(ev["error"])
                        low_ev = str(err_msg or "").lower()
                        if any(tok in low_ev for tok in ("google.com/sorry", "/sorry/index", "google_verification_required", "verification gate", "http 405")):
                            _record_ip_verification_gate(str(cand.get("t3_label") or f"slot-{cand.get('slot')}"))
                            return {"ok": False, "role": role, "account": str(cand.get("t3_label") or ""), "error": str(err_msg), "steps_used": steps_used}
                        step_err = str(err_msg)
                        break
                    for ch in ev.get("choices", []):
                        dl = ch.get("delta", {})
                        if dl.get("reasoning_content"):
                            sub_last_real_ts = time.monotonic()
                        if dl.get("content"):
                            sub_last_real_ts = time.monotonic()
                            txt_parts.append(str(dl["content"]))
                        for tcd in dl.get("tool_calls") or []:
                            if not isinstance(tcd, dict):
                                continue
                            sub_last_real_ts = time.monotonic()
                            tidx = int(tcd.get("index") or 0)
                            slot_tc = tc_by_idx.setdefault(
                                tidx,
                                {"id": tcd.get("id") or f"sub_{uuid.uuid4().hex[:12]}", "type": "function", "function": {"name": "", "arguments": ""}},
                            )
                            if tcd.get("id"):
                                slot_tc["id"] = str(tcd["id"])
                            fn = tcd.get("function") or {}
                            if fn.get("name"):
                                slot_tc["function"]["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                slot_tc["function"]["arguments"] += str(fn["arguments"])
                if step_err:
                    continue
                if not txt_parts and not tc_by_idx:
                    step_err = "Empty response from gateway"
                    continue
                cand_reply = "".join(txt_parts).strip()
                if not tc_by_idx and (is_broken_or_truncated_reply(cand_reply, True) or is_gemini_builtin_media_refusal(cand_reply)):
                    _record_model_tier_failure(cand_model, cand.get("slot") or "")
                    step_err = f"Canned/broken reply from {cand.get('t3_label')}: {cand_reply[:80]}"
                    continue
                _clear_model_tier_failure(cand_model)
                active_sub_acct = cand
                sub_label = str(cand.get("t3_label") or f"slot-{cand.get('slot')}")
                break
            except LocalCooldownError as exc:
                return {"ok": False, "role": role, "account": sub_label, "error": str(exc), "steps_used": steps_used}
            except RpcError as exc:
                return {"ok": False, "role": role, "account": sub_label, "error": str(exc), "steps_used": steps_used}
            except Exception as exc:  # noqa: BLE001
                step_err = f"{type(exc).__name__}: {exc}"
                continue
            finally:
                try:
                    conn.close()
                except OSError:
                    pass
        if step_err:
            return {"ok": False, "role": role, "account": sub_label, "error": step_err, "steps_used": steps_used}

        reply = "".join(txt_parts).strip()
        tcalls = [tc_by_idx[k] for k in sorted(tc_by_idx) if tc_by_idx[k]["function"]["name"]]
        if not tcalls:
            final_answer = reply
            break

        sub_msgs.append({"role": "assistant", "content": reply or None, "tool_calls": tcalls})
        for tc in tcalls:
            if turn.cancelled.is_set():
                return {"ok": False, "role": role, "error": "Cancelled by user", "steps_used": steps_used}
            fn_name = str(tc["function"]["name"]).strip()
            try:
                p_args = json.loads(tc["function"]["arguments"] or "{}")
                if not isinstance(p_args, dict):
                    p_args = {}
            except json.JSONDecodeError:
                p_args = {}
            if session_id:
                t_title, _, _ = _tool_meta(fn_name, p_args, cwd)
                update(session_id, "agent_thought_chunk", f"[Subagent · {role}] {t_title}\n")
            _, res_obj = execute_agent_tool(
                fn_name,
                p_args,
                cwd,
                turn,
                account,
                session_id=session_id,
                session_mcp_servers=session_mcp_servers,
                default_flow_profile=default_flow_profile,
            )
            res_str = sanitize_drive_urls_fast(json.dumps(res_obj, ensure_ascii=False))
            if len(res_str) > 10000:
                res_str = res_str[:10000] + "\n... [truncated]"
            sub_msgs.append({"role": "tool", "tool_call_id": tc["id"], "name": fn_name, "content": res_str})

    if session_id:
        update(session_id, "agent_thought_chunk", f"[Subagent · {role}] Finished in {steps_used} step(s).\n")
    return {
        "ok": True,
        "role": role,
        "account": sub_label,
        "readonly": readonly,
        "steps_used": steps_used,
        "result": final_answer or "(subagent completed without summary text)",
    }


GEMINI_CONNECTORS_URL = "https://gemini.google.com/customize/connectors"

# Maps normalized app/extension aliases (English & Arabic) -> (Gemini connector card name, friendly display label)
GEMINI_CONNECTOR_ALIASES: dict[str, tuple[str, str]] = {
    "google workspace": ("Google Workspace", "Google Workspace (Drive, Gmail, Docs, Calendar, Keep, Tasks)"),
    "workspace": ("Google Workspace", "Google Workspace (Drive, Gmail, Docs, Calendar, Keep, Tasks)"),
    "google drive": ("Google Workspace", "Google Drive (via Google Workspace)"),
    "drive": ("Google Workspace", "Google Drive (via Google Workspace)"),
    "google-drive": ("Google Workspace", "Google Drive (via Google Workspace)"),
    "gmail": ("Google Workspace", "Gmail (via Google Workspace)"),
    "google docs": ("Google Workspace", "Google Docs (via Google Workspace)"),
    "docs": ("Google Workspace", "Google Docs (via Google Workspace)"),
    "google sheets": ("Google Workspace", "Google Sheets (via Google Workspace)"),
    "sheets": ("Google Workspace", "Google Sheets (via Google Workspace)"),
    "google slides": ("Google Workspace", "Google Slides (via Google Workspace)"),
    "slides": ("Google Workspace", "Google Slides (via Google Workspace)"),
    "google calendar": ("Google Workspace", "Google Calendar (via Google Workspace)"),
    "calendar": ("Google Workspace", "Google Calendar (via Google Workspace)"),
    "google keep": ("Google Workspace", "Google Keep (via Google Workspace)"),
    "keep": ("Google Workspace", "Google Keep (via Google Workspace)"),
    "google tasks": ("Google Workspace", "Google Tasks (via Google Workspace)"),
    "tasks": ("Google Workspace", "Google Tasks (via Google Workspace)"),
    "جوجل درايف": ("Google Workspace", "Google Drive (via Google Workspace)"),
    "درايف": ("Google Workspace", "Google Drive (via Google Workspace)"),
    "جيميل": ("Google Workspace", "Gmail (via Google Workspace)"),
    "مستندات جوجل": ("Google Workspace", "Google Docs (via Google Workspace)"),
    "مساحة عمل جوجل": ("Google Workspace", "Google Workspace (Drive, Gmail, Docs)"),
    "search services": ("Search services", "Google Search Services (Search, Maps, Flights, Hotels)"),
    "google search": ("Search services", "Google Search Services (Search, Maps, Flights, Hotels)"),
    "google maps": ("Search services", "Google Maps (via Search services)"),
    "maps": ("Search services", "Google Maps (via Search services)"),
    "google flights": ("Search services", "Google Flights (via Search services)"),
    "flights": ("Search services", "Google Flights (via Search services)"),
    "google hotels": ("Search services", "Google Hotels (via Search services)"),
    "hotels": ("Search services", "Google Hotels (via Search services)"),
    "google shopping": ("Search services", "Google Shopping (via Search services)"),
    "google news": ("Search services", "Google News (via Search services)"),
    "خرائط جوجل": ("Search services", "Google Maps (via Search services)"),
    "google photos": ("Google Photos", "Google Photos"),
    "photos": ("Google Photos", "Google Photos"),
    "صور جوجل": ("Google Photos", "Google Photos"),
    "youtube music": ("YouTube Music", "YouTube Music"),
    "youtube": ("YouTube", "YouTube"),
    "يوتيوب": ("YouTube", "YouTube"),
    "google contacts": ("Contacts", "Google Contacts"),
    "contacts": ("Contacts", "Google Contacts"),
    "جهات الاتصال": ("Contacts", "Google Contacts"),
    "github": ("GitHub", "GitHub"),
    "canva": ("Canva", "Canva"),
    "dropbox": ("Dropbox", "Dropbox"),
    "shopify": ("Shopify", "Shopify"),
    "adobe": ("Adobe", "Adobe"),
    "google ads": ("Google Ads", "Google Ads"),
    "google business profile": ("Google Business Profile", "Google Business Profile"),
    "any.do": ("Any.do", "Any.do"),
    "granola": ("Granola", "Granola"),
    "hootsuite": ("Hootsuite", "Hootsuite"),
    "picsart": ("Picsart", "Picsart"),
    "vistaprint": ("VistaPrint", "VistaPrint"),
    "webflow": ("Webflow", "Webflow"),
    "wispr": ("Wispr", "Wispr"),
    "wix": ("Wix", "Wix"),
    "monday.com": ("monday.com", "monday.com"),
    "xero": ("Xero", "Xero"),
    "fever": ("Fever", "Fever"),
}

AGX_AVAILABLE_COMMANDS: list[dict[str, Any]] = [
    {
        "name": "accounts",
        "description": "List all 8 Google Gemini & Google Flow accounts with live status, credits, and active selection",
    },
    {
        "name": "use",
        "description": "Switch active Google Gemini account and/or Google Flow profile inside this same chat (e.g. /use mego, /use bokl393, /use flow auto)",
        "input": {"hint": "<bokl393|safeone|mego|md2077|md2088|md2099|md393|okaaborg|auto|gemini <name>|flow <name|auto>>"},
    },
    {
        "name": "apps",
        "description": "List installed and available Gemini Web Connected Apps (Google Workspace/Drive, YouTube, Photos, etc.)",
    },
    {
        "name": "connect",
        "description": "Connect/turn on a Gemini Web app right from chat (e.g. /connect drive, /connect workspace, /connect youtube)",
        "input": {"hint": "<drive|workspace|gmail|youtube|photos|maps|contacts|github|...>"},
    },
    {
        "name": "refresh",
        "description": "Refresh the active Google account's session cookies/tokens from its saved browser profile",
        "input": {"hint": "[bokl393|safeone|mego|md2077|...|all]"},
    },
    {
        "name": "signin",
        "description": "Open a visible Brave browser window for you to sign in or complete Google verification directly and import the fresh session",
        "input": {"hint": "[bokl393|safeone|mego|md2077|...]"},
    },
    {
        "name": "mode",
        "description": "Switch execution mode inside this chat: auto (full autonomous), ask (confirm steps), plan (read-only), or chat (web chat only)",
        "input": {"hint": "<auto|ask|plan|chat>"},
    },
    {
        "name": "auto",
        "description": "Switch to Auto mode (full autonomous long-horizon execution without pausing for approvals)",
    },
    {
        "name": "ask",
        "description": "Switch to Ask mode (explain plan and confirm before major writes or multi-step execution)",
    },
    {
        "name": "plan",
        "description": "Switch to Plan mode (read-only research and planning without modifying files)",
    },
    {
        "name": "reset-cooldown",
        "description": "Clear local AGX IP/model cooldown immediately (use after switching networks/IP)",
    },
]


def advertise_commands(session_id: str) -> None:
    send(
        method="session/update",
        params={
            "sessionId": session_id,
            "update": {
                "sessionUpdate": "available_commands_update",
                "availableCommands": AGX_AVAILABLE_COMMANDS,
            },
        },
    )


def resolve_connector_name(raw_name: str) -> tuple[str, str] | None:
    cleaned = re.sub(r"[\s_\-]+", " ", (raw_name or "").strip().strip("\"'`.,!؟?")).lower()
    cleaned = re.sub(r"^(?:the|a|an|app|extension|connector|تطبيق|إضافة|أداة)\s+", "", cleaned).strip()
    cleaned = re.sub(r"\s+(?:app|extension|connector|tool|integration)$", "", cleaned).strip()
    if not cleaned:
        return None
    if cleaned in GEMINI_CONNECTOR_ALIASES:
        return GEMINI_CONNECTOR_ALIASES[cleaned]
    for alias, target in GEMINI_CONNECTOR_ALIASES.items():
        if alias in cleaned or cleaned in alias:
            return target
    return None


def extract_t3_context_and_user_prompt(raw: str) -> tuple[str, str]:
    """Extract clean user prompt AND preserve T3 Code's active plugin hints (<t3_app_plugins>) & instructions for the model."""
    text = (raw or "").strip()
    if not text:
        return "", ""
    ctx_parts: list[str] = []
    for tag in ("t3_app_plugins", "t3_active_plugins"):
        for m_tag in re.finditer(rf"<{tag}>\s*(.*?)\s*</{tag}>", text, re.S):
            body = m_tag.group(1).strip()
            if body:
                ctx_parts.append(f"<{tag}>\n{body[:1500]}\n</{tag}>")
    m_inst = re.search(r"<t3_code_instructions>\s*(.*?)\s*</t3_code_instructions>", text, re.S)
    if m_inst:
        inst_txt = m_inst.group(1).strip()
        if inst_txt:
            ctx_parts.append(f"<t3_code_instructions>\n{inst_txt[:1800]}\n</t3_code_instructions>")

    m_user = re.search(r"<user_request>\s*(.*?)\s*</user_request>", text, re.S)
    if m_user:
        user_prompt = m_user.group(1).strip()
        # Strip any nested <t3_app_plugins> or <t3_code_instructions> from visible user_prompt while preserving them in ctx_parts
        user_prompt = re.sub(
            r"<(?:t3_code_instructions|t3_app_plugins|t3_active_plugins|runtime_info|pull_request_linking)>.*?</(?:t3_code_instructions|t3_app_plugins|t3_active_plugins|runtime_info|pull_request_linking)>",
            "",
            user_prompt,
            flags=re.S,
        ).strip()
        if user_prompt:
            return user_prompt, "\n\n".join(ctx_parts)

    cleaned = re.sub(
        r"<(?:t3_code_instructions|t3_app_plugins|t3_active_plugins|runtime_info|pull_request_linking)>.*?</(?:t3_code_instructions|t3_app_plugins|t3_active_plugins|runtime_info|pull_request_linking)>",
        "",
        text,
        flags=re.S,
    ).strip()
    return (cleaned or text), "\n\n".join(ctx_parts)


def unwrap_t3_user_prompt(raw: str) -> str:
    """Extract the clean user message from T3 Code's system instruction XML wrapper."""
    user_prompt, _ = extract_t3_context_and_user_prompt(raw)
    return user_prompt


_OWNER_ONLY_BLOCKER_TOKENS = (
    "uploadconsentrequirederror",
    "upload-consent-required",
    "flow-upload-consent-dialog",
    "accept-upload-terms",
    "gflow auth open",
    "rights to use this image",
    "rights to use this video",
    "session expired",
    "click sign in",
    "external third-party oauth",
    "request_secret",
    "captcha",
)


def is_fixable_tool_failure(failures: list[dict[str, str]]) -> bool:
    """Return True if the latest failed tool call(s) look like fixable engineering/runtime errors rather than owner-only gates."""
    if not failures:
        return False
    combined = " ".join(f"{f.get('tool', '')} {f.get('detail', '')}" for f in failures).lower()
    if any(tok in combined for tok in _OWNER_ONLY_BLOCKER_TOKENS):
        return False
    return True


def detect_connector_hint_from_prompt(prompt_text: str) -> tuple[str, str] | None:
    """Infer a Google connector from explicit URLs or @mentions in the user's prompt."""
    low = (prompt_text or "").lower()
    if any(
        tok in low
        for tok in (
            "drive.google.com",
            "docs.google.com",
            "sheets.google.com",
            "slides.google.com",
            "mail.google.com",
            "calendar.google.com",
            "@google-drive",
            "@google-workspace",
            "@gmail",
            "@google-docs",
        )
    ):
        return ("Google Workspace", "Google Drive / Workspace")
    if any(tok in low for tok in ("photos.google.com", "@google-photos")):
        return ("Google Photos", "Google Photos")
    if any(tok in low for tok in ("youtube.com", "youtu.be", "@youtube")):
        return ("YouTube", "YouTube")
    return None


def detect_gemini_app_permission(reply_text: str, prompt_text: str = "") -> tuple[str, str] | None:
    """Detect when Gemini Web asks for permission to turn on/connect an app or extension."""
    text = (reply_text or "").strip()
    if not text or len(text) > 1000:
        return None
    low = text.lower()

    en_patterns = (
        r"(?:i(?:'|’)ll |i will |i )?need your permission to (?:turn on|enable|connect|use|access) (?:the )?([^\.\n!?]{2,60})",
        r"(?:please |first,?\s*)?(?:turn on|enable|connect) (?:the )?([^\.\n!?]{2,60}?)\s+(?:app|extension|connector)(?:\s+in gemini|\s+first|\.|!|\?|$)",
        r"don(?:'|’)t have (?:access|permission) to (?:use |access )?(?:your )?([^\.\n!?]{2,60})",
        r"permission to turn on (?:the )?([^\.\n!?]{2,60})",
        r"connect (?:your )?([^\.\n!?]{2,50}?) (?:to|in) gemini",
    )
    for pat in en_patterns:
        m = re.search(pat, low)
        if m:
            resolved = resolve_connector_name(m.group(1))
            if resolved:
                return resolved

    ar_patterns = (
        r"(?:إذنك|أذنك|صلاحية|موافقتك).{0,35}(?:لتشغيل|لتفعيل|لربط|لاستخدام|للوصول إلى|للوصول لـ)\s*(?:تطبيق|إضافة)?\s*([^\.\n،!؟]{2,60})",
        r"(?:يرجى|أحتاج|تحتاج).{0,25}(?:تفعيل|تشغيل|ربط)\s+(?:تطبيق|إضافة)?\s*([^\.\n،!؟]{2,60})",
    )
    for pat in ar_patterns:
        m = re.search(pat, text)
        if m:
            resolved = resolve_connector_name(m.group(1))
            if resolved:
                return resolved

    # Fallback: explicit permission wording + known connector mentioned in reply or prompt
    has_perm_cue = any(
        cue in low
        for cue in (
            "need your permission",
            "permission to turn on",
            "turn on the ",
            "connected apps",
            "extensions settings",
            "إذنك لتشغيل",
            "صلاحية لتشغيل",
            "تفعيل تطبيق",
        )
    )
    if has_perm_cue:
        combined = f"{text}\n{prompt_text}".lower()
        for alias, target in GEMINI_CONNECTOR_ALIASES.items():
            if len(alias) >= 4 and alias in combined:
                return target
    return None


def _browser_env() -> dict[str, str]:
    env = os.environ.copy()
    if len(env.get("TMPDIR", "")) > 40 and os.path.isdir("/tmp"):
        env["TMPDIR"] = "/tmp"
    return env


def _open_connectors_cdp(
    account: dict[str, Any],
    cancel_event: threading.Event | None = None,
) -> tuple[subprocess.Popen[Any], MinimalCdpClient, Path] | tuple[None, None, None]:
    browser_bin, is_snap_brave = find_chromium_browser()
    profile_dir = browser_profile_dir(account, is_snap_brave)
    if not profile_dir.exists():
        return None, None, None
    cleanup_profile_browsers(profile_dir)

    cdp_port = allocate_loopback_port()
    proc = subprocess.Popen(
        [
            browser_bin,
            f"--user-data-dir={profile_dir}",
            f"--remote-debugging-port={cdp_port}",
            "--headless=new",
            "--no-first-run",
            "--no-default-browser-check",
            "--window-size=1280,900",
            GEMINI_CONNECTORS_URL,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env=_browser_env(),
    )
    with _ACTIVE_LOGIN_LOCK:
        _ACTIVE_LOGIN_PROCS.add(proc)

    ws_url: str | None = None
    ready_deadline = time.monotonic() + 12.0
    while time.monotonic() < ready_deadline:
        if cancel_event and cancel_event.is_set():
            break
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=1.0) as res:
                targets = json.load(res)
            for t in targets:
                if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                    ws_url = str(t["webSocketDebuggerUrl"])
                    break
            if ws_url:
                break
        except Exception:  # noqa: BLE001
            time.sleep(0.25)

    if not ws_url:
        with _ACTIVE_LOGIN_LOCK:
            _ACTIVE_LOGIN_PROCS.discard(proc)
        terminate_process(proc)
        cleanup_profile_browsers(profile_dir)
        return None, None, None

    cdp = MinimalCdpClient(ws_url, timeout=15.0)
    hydrate_deadline = time.monotonic() + 20.0
    while time.monotonic() < hydrate_deadline:
        if cancel_event and cancel_event.is_set():
            break
        if proc.poll() is not None:
            break
        try:
            ev = cdp.call(
                "Runtime.evaluate",
                {
                    "expression": (
                        "JSON.stringify({"
                        "url: location.href,"
                        "addCount: document.querySelectorAll('button[aria-label^=\"Add \"]').length,"
                        "titleCount: document.querySelectorAll('span.title-text').length"
                        "})"
                    ),
                    "returnByValue": True,
                },
            )
            info = json.loads(ev.get("result", {}).get("value") or "{}")
            url = str(info.get("url") or "")
            if "accounts.google.com" in url:
                break
            if int(info.get("addCount") or 0) > 0 or int(info.get("titleCount") or 0) >= 8:
                time.sleep(0.8)
                break
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.5)
    return proc, cdp, profile_dir


def _close_connectors_cdp(proc: subprocess.Popen[Any] | None, cdp: MinimalCdpClient | None, profile_dir: Path | None) -> None:
    if cdp is not None:
        try:
            cdp.call("Browser.close")
        except OSError:
            pass
        cdp.close()
    if proc is not None:
        with _ACTIVE_LOGIN_LOCK:
            _ACTIVE_LOGIN_PROCS.discard(proc)
        terminate_process(proc)
    if profile_dir is not None:
        cleanup_profile_browsers(profile_dir)


def list_gemini_connectors(account: dict[str, Any], cancel_event: threading.Event | None = None) -> dict[str, Any]:
    """Read installed and available Gemini Web connectors for this account."""
    proc, cdp, profile_dir = _open_connectors_cdp(account, cancel_event)
    if proc is None or cdp is None:
        return {"ok": False, "error": "Could not open saved browser profile for this Google account."}
    try:
        ev = cdp.call(
            "Runtime.evaluate",
            {
                "expression": """(() => {
                    const url = location.href;
                    if (url.includes('accounts.google.com')) return JSON.stringify({ok: false, error: 'session_expired', url});
                    const addNames = Array.from(document.querySelectorAll('button[aria-label^="Add "]'))
                        .map(b => (b.getAttribute('aria-label') || '').replace(/^Add\\s+/i, '').trim())
                        .filter(Boolean);
                    const addSet = new Set(addNames.map(n => n.toLowerCase()));
                    const allTitles = Array.from(document.querySelectorAll('span.title-text'))
                        .map(s => (s.innerText || '').trim())
                        .filter(Boolean);
                    const navNoise = new Set(['New chat','Library','Images','Scheduled','Customize','More','Activity','Business','Productivity suite','Travel planning']);
                    const installed = allTitles.filter(t => !navNoise.has(t) && !addSet.has(t.toLowerCase()));
                    return JSON.stringify({ok: true, url, installed, available: addNames});
                })()""",
                "returnByValue": True,
            },
        )
        return json.loads(ev.get("result", {}).get("value") or '{"ok": false, "error": "empty"}')
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}
    finally:
        _close_connectors_cdp(proc, cdp, profile_dir)


def connect_gemini_app(
    account: dict[str, Any],
    connector_name: str,
    cancel_event: threading.Event | None = None,
) -> tuple[bool, str]:
    """Turn on/connect a Gemini Web connector headlessly using this account's saved browser profile."""
    proc, cdp, profile_dir = _open_connectors_cdp(account, cancel_event)
    if proc is None or cdp is None:
        return False, "Could not launch this account's saved browser profile. Try signing in again."
    try:
        ev_url = cdp.call("Runtime.evaluate", {"expression": "location.href", "returnByValue": True})
        cur_url = str(ev_url.get("result", {}).get("value") or "")
        if "accounts.google.com" in cur_url:
            return False, "Google browser session expired. Click Sign in on this provider in T3 Code first."

        target_json = json.dumps(connector_name)
        ev_click = cdp.call(
            "Runtime.evaluate",
            {
                "expression": f"""(() => {{
                    const target = {target_json};
                    const targetLow = target.toLowerCase();
                    const buttons = Array.from(document.querySelectorAll('button[aria-label]'));
                    const addBtn = buttons.find(b => (b.getAttribute('aria-label') || '').trim().toLowerCase() === ('add ' + targetLow))
                        || buttons.find(b => {{
                            const al = (b.getAttribute('aria-label') || '').trim().toLowerCase();
                            return al.startsWith('add ') && al.includes(targetLow);
                        }});
                    if (!addBtn) {{
                        const titles = Array.from(document.querySelectorAll('span.title-text')).map(s => (s.innerText || '').trim().toLowerCase());
                        if (titles.includes(targetLow)) {{
                            return JSON.stringify({{status: 'already_connected'}});
                        }}
                        return JSON.stringify({{status: 'not_found'}});
                    }}
                    addBtn.scrollIntoView({{block: 'center'}});
                    addBtn.click();
                    return JSON.stringify({{status: 'clicked_add', label: addBtn.getAttribute('aria-label')}});
                }})()""",
                "returnByValue": True,
            },
        )
        click_res = json.loads(ev_click.get("result", {}).get("value") or "{}")
        status = click_res.get("status")
        if status == "already_connected":
            return True, "already_connected"
        if status != "clicked_add":
            return False, f"Connector '{connector_name}' was not found on gemini.google.com/customize/connectors."

        # Wait for confirmation dialog ("Connect" / "Continue" / "Allow" / "Turn on") or immediate activation
        confirm_clicked = False
        deadline = time.monotonic() + 14.0
        while time.monotonic() < deadline:
            if cancel_event and cancel_event.is_set():
                return False, "cancelled"
            ev_check = cdp.call(
                "Runtime.evaluate",
                {
                    "expression": f"""(() => {{
                        const url = location.href;
                        const targetLow = {target_json}.toLowerCase();
                        const stillHasAdd = Array.from(document.querySelectorAll('button[aria-label]'))
                            .some(b => (b.getAttribute('aria-label') || '').trim().toLowerCase() === ('add ' + targetLow));
                        const dialogBtns = Array.from(document.querySelectorAll('[role="dialog"] button, mat-dialog-container button, .cdk-overlay-pane button'));
                        const confirmWords = ['connect', 'continue', 'allow', 'turn on', 'enable', 'agree', 'accept', 'اتصال', 'ربط', 'متابعة', 'تفعيل', 'سماح', 'موافق'];
                        let clicked = null;
                        for (const b of dialogBtns) {{
                            const txt = (b.innerText || b.getAttribute('aria-label') || '').replace(/\\s+/g, ' ').trim().toLowerCase();
                            if (!txt || b.disabled) continue;
                            if (confirmWords.includes(txt) || confirmWords.some(w => txt === w || txt.startsWith(w + ' '))) {{
                                b.click();
                                clicked = txt;
                                break;
                            }}
                        }}
                        return JSON.stringify({{url, stillHasAdd, clicked, dialogCount: dialogBtns.length}});
                    }})()""",
                    "returnByValue": True,
                },
            )
            st = json.loads(ev_check.get("result", {}).get("value") or "{}")
            st_url = str(st.get("url") or "")
            if st_url and "gemini.google.com" not in st_url:
                return False, f"Connector '{connector_name}' requires external third-party OAuth sign-in ({st_url})."
            if st.get("clicked"):
                confirm_clicked = True
                time.sleep(1.5)
                continue
            if not st.get("stillHasAdd"):
                # Sync refreshed cookies back into agx so the gateway picks up updated session state.
                try:
                    cookies_res = cdp.call("Storage.getCookies")
                    cookie_header, cookie_names = build_google_cookie_header(cookies_res.get("cookies", []))
                    if "__Secure-1PSID" in cookie_names and cookie_header:
                        run_agx_cli(account, ["login", "--from-stdin"], stdin_text=cookie_header, timeout=25.0)
                except Exception:  # noqa: BLE001
                    pass
                return True, "connected"
            time.sleep(0.5)

        if confirm_clicked:
            return True, "connected"
        return False, f"Timed out waiting for '{connector_name}' connection confirmation on Gemini Web."
    except Exception as exc:  # noqa: BLE001
        return False, f"Failed to connect '{connector_name}': {exc}"
    finally:
        _close_connectors_cdp(proc, cdp, profile_dir)


def terminate_process(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=3)
    except Exception:  # noqa: BLE001
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass


def cleanup_profile_browsers(profile_dir: Path) -> None:
    """Terminate any lingering browser process holding this slot's isolated user-data-dir and clear stale locks."""
    marker = f"--user-data-dir={profile_dir}".encode("utf-8")
    killed_any = False
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\x00")
        except OSError:
            continue
        if not argv or not argv[0]:
            continue
        exe = os.path.basename(argv[0].decode("utf-8", errors="ignore"))
        if exe not in ("brave", "chrome", "chromium", "msedge"):
            continue
        if any(arg == marker for arg in argv[1:]):
            try:
                os.kill(pid, signal.SIGTERM)
                killed_any = True
            except OSError:
                pass
    if killed_any:
        time.sleep(0.6)
    for lock_name in ("SingletonLock", "SingletonSocket", "SingletonCookie"):
        (profile_dir / lock_name).unlink(missing_ok=True)


def cleanup_login_browsers() -> None:
    with _ACTIVE_LOGIN_LOCK:
        procs = list(_ACTIVE_LOGIN_PROCS)
        _ACTIVE_LOGIN_PROCS.clear()
    for proc in procs:
        terminate_process(proc)


def write_private_json(target: Path, data: dict[str, Any], expected: bytes | None = None) -> None:
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as handle:
        pending = Path(handle.name)
        try:
            os.chmod(pending, 0o600)
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.close()
            if expected is not None and target.read_bytes() != expected:
                raise RuntimeError(f"{target.name} changed during setup. Run the setup command again.")
            os.replace(pending, target)
        finally:
            pending.unlink(missing_ok=True)


def session_file(session_id: str) -> Path:
    if not isinstance(session_id, str) or len(session_id) != 32 or any(ch not in "0123456789abcdef" for ch in session_id):
        raise RpcError(-32602, "Invalid AGX session ID.")
    return SESSION_DIR / f"{session_id}.json"


def load_session(session_id: str) -> dict[str, Any]:
    try:
        return json.loads(session_file(session_id).read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RpcError(-32602, "AGX session was not found.") from error


def save_session(session_id: str, session: dict[str, Any]) -> None:
    write_private_json(session_file(session_id), session)


def load_accounts() -> list[dict[str, Any]]:
    data = json.loads(ACCOUNTS_FILE.read_text(encoding="utf-8"))
    accounts = data.get("accounts")
    if not isinstance(accounts, list) or not accounts:
        raise RuntimeError(f"No accounts defined in {ACCOUNTS_FILE}.")
    return accounts


def _safe_profile_slug(raw: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "-" for ch in raw.strip())
    return cleaned.strip("-_") or "default"


def resolve_slot_account(slot_hint: str | None = None) -> dict[str, Any]:
    # Support dynamic per-instance env configuration from T3 Code's built-in Google Gemini Web driver.
    env_home = os.environ.get("AGX_HOME", "").strip()
    env_port = os.environ.get("AGX_GATEWAY_PORT", "").strip()
    if env_home and env_port.isdigit():
        instance_id = os.environ.get("AGX_INSTANCE_ID", "").strip() or Path(env_home).name
        label = os.environ.get("AGX_LABEL", "").strip() or f"Google {instance_id}"
        slot_num_raw = os.environ.get("AGX_GOOGLE_SLOT", "").strip()
        slot_num: int | str = int(slot_num_raw) if slot_num_raw.isdigit() else instance_id
        profile_name = (
            f"agx-google-slot-{slot_num}"
            if isinstance(slot_num, int)
            else f"agx-google-{_safe_profile_slug(instance_id)}"
        )
        return {
            "slot": slot_num,
            "t3_instance_id": instance_id,
            "t3_label": label,
            "agx_home": env_home,
            "gateway_port": int(env_port),
            "profile_name": profile_name,
        }

    accounts = load_accounts()
    raw = (slot_hint or os.environ.get("AGX_GOOGLE_SLOT") or "").strip()
    if not raw:
        return accounts[0]
    for account in accounts:
        if (
            str(account.get("slot")) == raw
            or str(account.get("t3_instance_id") or "") == raw
            or str(account.get("opencode_provider") or "") == raw
        ):
            return account
    raise RuntimeError(f"Unknown AGX Google slot: {raw}")


def find_chromium_browser() -> tuple[str, bool]:
    """Return (executable_path, is_snap_brave)."""
    override = os.environ.get("AGX_LOGIN_BROWSER", "").strip()
    if override and Path(override).exists():
        return override, "/snap/brave" in override or override == "/snap/bin/brave"

    candidates = (
        ("google-chrome-stable", False),
        ("google-chrome", False),
        ("chromium", False),
        ("chromium-browser", False),
        ("brave-browser", False),
        ("/snap/bin/brave", True),
        ("brave", False),
        ("microsoft-edge-stable", False),
        ("microsoft-edge", False),
    )
    for name, is_snap in candidates:
        resolved = name if name.startswith("/") else shutil.which(name)
        if resolved and Path(resolved).exists():
            snap_flag = is_snap or resolved.startswith("/snap/")
            return resolved, snap_flag
    raise RpcError(
        -32603,
        "No supported Chromium browser (Chrome, Chromium, Brave, or Edge) was found for Google sign-in.",
    )


def browser_profile_dir(account: dict[str, Any], is_snap_brave: bool) -> Path:
    profile_name = str(account.get("profile_name") or "").strip()
    if not profile_name:
        slot = account.get("slot")
        profile_name = (
            f"agx-google-slot-{slot}"
            if isinstance(slot, int) or (isinstance(slot, str) and slot.isdigit())
            else f"agx-google-{_safe_profile_slug(str(account.get('t3_instance_id') or slot or 'default'))}"
        )
    if is_snap_brave:
        # Snap-confined Brave blocks dot-directories under $HOME, so store per-account profiles under ~/snap/brave/common.
        return Path.home() / "snap" / "brave" / "common" / profile_name
    return Path(account["agx_home"]).expanduser() / "browser-profile"


def allocate_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class MinimalCdpClient:
    """Tiny loopback-only RFC6455 JSON-RPC client for Chrome DevTools Protocol."""

    def __init__(self, ws_url: str, timeout: float = 10.0) -> None:
        parsed = urllib.parse.urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        self._next_id = 0

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self._sock.sendall(handshake.encode("ascii"))

        response = b""
        while b"\r\n\r\n" not in response:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise OSError("CDP WebSocket closed during handshake.")
            response += chunk
        header_bytes, self._buf = response.split(b"\r\n\r\n", 1)
        status_line = header_bytes.split(b"\r\n", 1)[0]
        if b"101" not in status_line:
            raise OSError(f"CDP WebSocket handshake rejected: {status_line!r}")

        expected_accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected_accept.encode("ascii") not in header_bytes:
            raise OSError("Invalid CDP WebSocket accept header.")

    def _read_exact(self, size: int) -> bytes:
        while len(self._buf) < size:
            chunk = self._sock.recv(max(4096, size - len(self._buf)))
            if not chunk:
                raise OSError("CDP WebSocket connection closed.")
            self._buf += chunk
        out = self._buf[:size]
        self._buf = self._buf[size:]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        header = bytearray([0x80 | opcode])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _recv_message(self) -> str:
        fragments: list[bytes] = []
        while True:
            b1, b2 = self._read_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if masked else b""
            payload = self._read_exact(length)
            if masked:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            if opcode == 0x8:
                raise OSError("CDP WebSocket closed by browser.")
            if opcode == 0x9:
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            fragments.append(payload)
            if fin:
                return b"".join(fragments).decode("utf-8")

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._next_id += 1
        req_id = self._next_id
        payload = json.dumps({"id": req_id, "method": method, "params": params or {}}).encode("utf-8")
        self._send_frame(0x1, payload)
        while True:
            msg = json.loads(self._recv_message())
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise OSError(str(msg["error"]))
                return msg.get("result") or {}

    def close(self) -> None:
        try:
            self._send_frame(0x8, b"")
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass


def build_google_cookie_header(cdp_cookies: list[dict[str, Any]]) -> tuple[str, set[str]]:
    """Filter CDP cookies to the Google/Gemini whitelist and build a Cookie header."""
    selected: dict[str, tuple[int, str]] = {}
    for cookie in cdp_cookies:
        name = str(cookie.get("name") or "")
        if name not in GOOGLE_COOKIE_WHITELIST_SET:
            continue
        domain = str(cookie.get("domain") or "").lower()
        if domain not in ALLOWED_GOOGLE_HOSTS:
            continue
        value = str(cookie.get("value") or "")
        if not value:
            continue
        # Prefer gemini.google.com over .google.com if a cookie exists on both.
        priority = 2 if "gemini.google.com" in domain else 1
        previous = selected.get(name)
        if previous is None or priority >= previous[0]:
            selected[name] = (priority, value)

    ordered = [f"{name}={selected[name][1]}" for name in GOOGLE_COOKIE_WHITELIST if name in selected]
    return "; ".join(ordered), set(selected.keys())


def is_gemini_app_url(url: str) -> bool:
    if not url:
        return False
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        return False
    host = (parsed.hostname or "").lower()
    return host == "gemini.google.com"


def run_agx_cli(account: dict[str, Any], args: list[str], stdin_text: str | None = None, timeout: float = 45.0) -> subprocess.CompletedProcess[str]:
    agx_home = Path(account["agx_home"]).expanduser()
    agx_home.mkdir(mode=0o700, parents=True, exist_ok=True)
    env = dict(os.environ)
    env["AGX_HOME"] = str(agx_home)
    return subprocess.run(
        [sys.executable, str(AGX_CLI), *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
        check=False,
    )


def ensure_gateway_running(account: dict[str, Any]) -> dict[str, Any]:
    port = int(account["gateway_port"])
    try:
        return fetch_gateway_health(port, timeout=3.0)
    except OSError:
        pass

    agx_home = Path(account["agx_home"]).expanduser()
    if not (agx_home / "gateway_config.json").is_file():
        run_agx_cli(
            account,
            ["gateway", "init", "--host", "127.0.0.1", "--port", str(port), "--feature-mode", "chat"],
            timeout=20.0,
        )
    run_agx_cli(
        account,
        ["gateway", "start", "--daemon", "--host", "127.0.0.1", "--port", str(port), "--feature-mode", "chat"],
        timeout=20.0,
    )

    deadline = time.monotonic() + 8.0
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            return fetch_gateway_health(port, timeout=2.0)
        except OSError as error:
            last_error = error
            time.sleep(0.25)
    raise RpcError(-32603, f"Could not reach the local AGX gateway for {account['t3_label']} on port {port}.") from last_error


def fetch_gateway_health(port: int, timeout: float = 3.0) -> dict[str, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", "/health")
        with conn.getresponse() as response:
            if response.status != 200:
                raise OSError(f"Gateway /health returned HTTP {response.status}")
            return json.loads(response.read())
    finally:
        conn.close()


def read_gateway_api_key(account: dict[str, Any]) -> str:
    config_path = Path(account["agx_home"]).expanduser() / "gateway_config.json"
    if not config_path.is_file():
        run_agx_cli(account, ["gateway", "init", "--host", "127.0.0.1", "--port", str(account["gateway_port"])], timeout=20.0)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    key = next((entry["key"] for entry in config.get("keys", []) if entry.get("enabled", True) and entry.get("key")), None)
    if not key:
        raise RpcError(-32603, f"The local gateway key for {account['t3_label']} is missing.")
    return str(key)


def fetch_account_models(account: dict[str, Any]) -> list[tuple[str, str]]:
    """Read only the real live Gemini Web models available on this account (no legacy 2.5 compat aliases)."""
    state_path = Path(account["agx_home"]).expanduser() / "session_state.json"
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            avail = state.get("available_models")
            if isinstance(avail, list) and avail:
                category_map: dict[str, tuple[int, str, str]] = {
                    "MODE_CATEGORY_ULTRA": (0, "gemini-4-carbon", "Gemini 4 Carbon"),
                    "MODE_CATEGORY_PRO": (1, "gemini-4-neon", "Gemini 4 Neon"),
                    "MODE_CATEGORY_THINKING": (2, "gemini-thinking", "Gemini Thinking"),
                    "MODE_CATEGORY_FAST_DYNAMIC_THINKING": (3, "gemini-4-hydrogen", "Gemini 4 Hydrogen"),
                    "MODE_CATEGORY_FAST": (4, "gemini-4-hydrogen", "Gemini 4 Hydrogen"),
                    "MODE_CATEGORY_AUTO": (5, "gemini-auto", "Gemini Auto"),
                    "MODE_CATEGORY_FLASH_LITE": (5, "gemini-auto", "Gemini Auto"),
                }
                ranked: list[tuple[int, str, str]] = []
                seen_ids: set[str] = set()
                for rec in avail:
                    if not isinstance(rec, dict):
                        continue
                    cat = str(rec.get("mode_category") or "").strip()
                    title = str(rec.get("title") or "").strip()
                    desc = str(rec.get("description") or "").strip()
                    raw_id = str(rec.get("id") or "").strip()
                    if cat in category_map:
                        rank, slug, default_label = category_map[cat]
                        label = desc if (desc and len(desc) <= 28 and "." not in desc and title and title.lower() in desc.lower()) else (title or default_label)
                        if not label.lower().startswith("gemini"):
                            label = f"Gemini {label}"
                    elif raw_id:
                        rank, slug = 10, raw_id
                        label = title or desc or raw_id
                    else:
                        continue
                    if slug in seen_ids:
                        continue
                    seen_ids.add(slug)
                    ranked.append((rank, slug, label))
                if ranked:
                    ranked.sort(key=lambda item: item[0])
                    return [(slug, label) for _, slug, label in ranked]
        except (OSError, ValueError, TypeError):
            pass

    # If available_models was empty (e.g. otAQ7b was temporarily unavailable during sync),
    # return the clean base Gemini Web models without Ultra/suffix duplicates or 2.5 compat aliases.
    return list(FALLBACK_MODELS)


_LAST_SILENT_REFRESH: dict[str, float] = {}


_LAST_SILENT_REFRESH_REASON: dict[str, str] = {}


def try_silent_cookie_refresh(account: dict[str, Any]) -> bool:
    """Silently refresh expired Gemini Web cookies using this slot's saved isolated browser profile."""
    slot_key = str(account.get("t3_instance_id") or account.get("slot") or account.get("agx_home"))
    _LAST_SILENT_REFRESH_REASON.pop(slot_key, None)
    agx_home = Path(account["agx_home"]).expanduser()
    # Only attempt silent refresh for slots that already completed full sign-in previously.
    if not (agx_home / "cookie.txt").is_file() or not (agx_home / "session_state.json").is_file():
        return False
    now = time.monotonic()
    if now - _LAST_SILENT_REFRESH.get(slot_key, 0.0) < _SILENT_REFRESH_COOLDOWN_SECONDS:
        return False
    _LAST_SILENT_REFRESH[slot_key] = now

    try:
        browser_bin, is_snap_brave = find_chromium_browser()
    except RpcError:
        return False
    profile_dir = browser_profile_dir(account, is_snap_brave)
    if not profile_dir.exists():
        return False
    cleanup_profile_browsers(profile_dir)

    cdp_port = allocate_loopback_port()
    proc = subprocess.Popen(
        [
            browser_bin,
            f"--user-data-dir={profile_dir}",
            f"--remote-debugging-port={cdp_port}",
            "--headless=new",
            "--no-first-run",
            "--no-default-browser-check",
            "https://gemini.google.com/app",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    with _ACTIVE_LOGIN_LOCK:
        _ACTIVE_LOGIN_PROCS.add(proc)

    cdp: MinimalCdpClient | None = None
    try:
        ws_url: str | None = None
        ready_deadline = time.monotonic() + 10.0
        while time.monotonic() < ready_deadline:
            if proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/version", timeout=1.0) as res:
                    ws_url = json.load(res).get("webSocketDebuggerUrl")
                    if ws_url:
                        break
            except Exception:  # noqa: BLE001
                time.sleep(0.25)
        if not ws_url:
            return False

        cdp = MinimalCdpClient(ws_url, timeout=8.0)
        deadline = time.monotonic() + 18.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return False
            try:
                targets_res = cdp.call("Target.getTargets")
                page_urls = [
                    str(t.get("url") or "")
                    for t in targets_res.get("targetInfos", [])
                    if t.get("type") == "page"
                ]
            except OSError:
                time.sleep(0.5)
                continue

            # If Google redirected to sign-in or anti-bot verification, stop immediately so the user can complete it in a visible browser.
            if any("google.com/sorry" in u for u in page_urls):
                _LAST_SILENT_REFRESH_REASON[slot_key] = "sorry"
                return False
            if any("accounts.google.com" in u for u in page_urls):
                _LAST_SILENT_REFRESH_REASON[slot_key] = "signin"
                return False

            if any(is_gemini_app_url(u) for u in page_urls):
                time.sleep(1.5)
                try:
                    cookies_res = cdp.call("Storage.getCookies")
                except OSError:
                    return False
                cookie_header, cookie_names = build_google_cookie_header(cookies_res.get("cookies", []))
                has_core = "__Secure-1PSID" in cookie_names and "__Secure-1PSIDTS" in cookie_names
                if has_core and cookie_header:
                    result = run_agx_cli(account, ["login", "--from-stdin"], stdin_text=cookie_header, timeout=30.0)
                    if result.returncode == 0:
                        health = ensure_gateway_running(account)
                        if health.get("loggedIn"):
                            _LAST_SILENT_REFRESH_REASON[slot_key] = "ok"
                            return True
                        time.sleep(0.5)
                        health = fetch_gateway_health(int(account["gateway_port"]), timeout=3.0)
                        if health.get("loggedIn"):
                            _LAST_SILENT_REFRESH_REASON[slot_key] = "ok"
                            return True
                    else:
                        err_out = f"{result.stderr or ''} {result.stdout or ''}".lower()
                        if "could not resolve host" in err_out or "curl: (6)" in err_out:
                            _LAST_SILENT_REFRESH_REASON[slot_key] = "dns"
                        elif "google.com/sorry" in err_out or "http 405" in err_out:
                            _LAST_SILENT_REFRESH_REASON[slot_key] = "sorry"
                        else:
                            _LAST_SILENT_REFRESH_REASON[slot_key] = "login_failed"
                return False
            time.sleep(0.5)
        return False
    except Exception:  # noqa: BLE001
        return False
    finally:
        if cdp is not None:
            try:
                cdp.call("Browser.close")
            except OSError:
                pass
            cdp.close()
        with _ACTIVE_LOGIN_LOCK:
            _ACTIVE_LOGIN_PROCS.discard(proc)
        terminate_process(proc)
        cleanup_profile_browsers(profile_dir)


def browser_sign_in(account: dict[str, Any], *, fresh: bool = False) -> None:
    """Open a dedicated browser window for Google sign-in and auto-import the Gemini Web session."""
    label = account["t3_label"]
    browser_bin, is_snap_brave = find_chromium_browser()
    profile_dir = browser_profile_dir(account, is_snap_brave)

    if fresh and profile_dir.exists():
        cleanup_profile_browsers(profile_dir)
        shutil.rmtree(profile_dir, ignore_errors=True)
    profile_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    cleanup_profile_browsers(profile_dir)
    try:
        os.chmod(profile_dir, 0o700)
    except OSError:
        pass

    cdp_port = allocate_loopback_port()
    start_url = LOGIN_URL_FRESH if fresh else LOGIN_URL_CHOOSER
    cmd = [
        browser_bin,
        f"--user-data-dir={profile_dir}",
        f"--remote-debugging-port={cdp_port}",
        "--no-first-run",
        "--no-default-browser-check",
        "--new-window",
        "--window-size=1120,840",
        start_url,
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    with _ACTIVE_LOGIN_LOCK:
        _ACTIVE_LOGIN_PROCS.add(proc)

    cdp: MinimalCdpClient | None = None
    try:
        # Wait for browser CDP endpoint to come online.
        ws_url: str | None = None
        ready_deadline = time.monotonic() + 20.0
        while time.monotonic() < ready_deadline:
            if proc.poll() is not None:
                raise RpcError(-32000, f"Sign-in browser for {label} exited before opening.")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/version", timeout=1.0) as res:
                    info = json.load(res)
                    ws_url = info.get("webSocketDebuggerUrl")
                    if ws_url:
                        break
            except Exception:  # noqa: BLE001
                time.sleep(0.25)
        if not ws_url:
            raise RpcError(-32603, f"Could not connect to the sign-in browser for {label}.")

        cdp = MinimalCdpClient(ws_url, timeout=10.0)
        deadline = time.monotonic() + LOGIN_TIMEOUT_SECONDS
        last_sync_attempt = 0.0
        last_cookie_hash = ""
        gemini_first_seen_at: float | None = None

        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RpcError(-32000, f"Browser window was closed before {label} finished signing in.")

            try:
                targets_res = cdp.call("Target.getTargets")
                page_urls = [
                    str(t.get("url") or "")
                    for t in targets_res.get("targetInfos", [])
                    if t.get("type") == "page"
                ]
            except OSError:
                if proc.poll() is not None:
                    raise RpcError(-32000, f"Browser window was closed before {label} finished signing in.")
                time.sleep(0.5)
                continue

            on_gemini = any(is_gemini_app_url(url) for url in page_urls)
            if not on_gemini:
                gemini_first_seen_at = None
                time.sleep(1.0)
                continue

            if gemini_first_seen_at is None:
                gemini_first_seen_at = time.monotonic()
                time.sleep(1.5)

            now = time.monotonic()
            if now - last_sync_attempt < 3.0:
                time.sleep(0.5)
                continue

            try:
                cookies_res = cdp.call("Storage.getCookies")
            except OSError:
                time.sleep(0.5)
                continue

            cookie_header, cookie_names = build_google_cookie_header(cookies_res.get("cookies", []))
            waited_on_gemini = now - (gemini_first_seen_at or now)
            has_full_core = "__Secure-1PSID" in cookie_names and "__Secure-1PSIDTS" in cookie_names
            has_fallback_core = (
                waited_on_gemini >= 15.0
                and "__Secure-1PSID" in cookie_names
                and bool(cookie_names & {"__Secure-1PSIDCC", "SAPISID", "SID"})
            )
            if not (has_full_core or has_fallback_core) or not cookie_header:
                time.sleep(1.0)
                continue

            cookie_hash = hashlib.sha256(cookie_header.encode("utf-8")).hexdigest()
            if cookie_hash == last_cookie_hash and now - last_sync_attempt < 8.0:
                time.sleep(1.0)
                continue

            last_sync_attempt = now
            last_cookie_hash = cookie_hash
            result = run_agx_cli(account, ["login", "--from-stdin"], stdin_text=cookie_header, timeout=45.0)
            if result.returncode == 0:
                state_path = Path(account["agx_home"]).expanduser() / "session_state.json"
                if state_path.is_file():
                    state = json.loads(state_path.read_text(encoding="utf-8"))
                    if state.get("logged_in"):
                        health = ensure_gateway_running(account)
                        if health.get("loggedIn"):
                            _clear_ip_verification_gate()
                            return
                        # Give the running gateway a moment to pick up the updated files.
                        time.sleep(0.5)
                        health = fetch_gateway_health(int(account["gateway_port"]), timeout=3.0)
                        if health.get("loggedIn"):
                            _clear_ip_verification_gate()
                            return
            time.sleep(1.5)

        raise RpcError(-32000, f"Sign-in for {label} timed out before Gemini Web finished loading.")
    finally:
        if cdp is not None:
            try:
                cdp.call("Browser.close")
            except OSError:
                pass
            cdp.close()
        with _ACTIVE_LOGIN_LOCK:
            _ACTIVE_LOGIN_PROCS.discard(proc)
        terminate_process(proc)
        cleanup_profile_browsers(profile_dir)


def clear_account_session(account: dict[str, Any]) -> None:
    agx_home = Path(account["agx_home"]).expanduser()
    for filename in ("cookie.txt", "session_state.json"):
        (agx_home / filename).unlink(missing_ok=True)
    # Also clear isolated browser profiles so the next sign-in prompts for account selection.
    for is_snap in (True, False):
        profile_dir = browser_profile_dir(account, is_snap)
        if profile_dir.exists():
            shutil.rmtree(profile_dir, ignore_errors=True)


def install_t3_providers() -> None:
    """Configure all 8 Google Gemini Web (AGX) accounts as separate T3 Code providers."""
    accounts = load_accounts()
    settings_path = SESSION_DIR.parents[2] / "settings.json"
    original = settings_path.read_bytes()
    data = json.loads(original)
    providers = data.setdefault("providerInstances", {})

    script = str(Path(__file__).resolve())
    try:
        os.chmod(script, 0o755)
    except OSError:
        pass

    for account in accounts:
        slot = int(account["slot"])
        instance_id = str(account.get("t3_instance_id") or f"google_agx_{slot}")
        label = str(account["t3_label"])
        providers[instance_id] = {
            "driver": "googleGemini",
            "displayName": label,
            "accentColor": "#4285F4",
            "enabled": True,
            "config": {
                "binaryPath": script,
                "agxHome": str(account["agx_home"]),
                "gatewayPort": str(account["gateway_port"]),
                "authMethodId": AUTH_METHOD_BROWSER,
            },
        }

    # Disable legacy OpenCode bridge and legacy merged single-provider instance so there is no clutter.
    for legacy_id in ("google_agx", "google_agx_direct"):
        legacy = providers.get(legacy_id)
        if isinstance(legacy, dict):
            legacy["enabled"] = False

    if data != json.loads(original):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        backup = settings_path.with_name(f"settings.json.bak-agx-per-account-{stamp}")
        with os.fdopen(os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
            handle.write(original)
        write_private_json(settings_path, data, expected=original)
        print(f"Backup: {backup}")
    print(f"Configured {len(accounts)} individual Google Gemini Web (AGX) providers in T3 Code.")


VALID_MODES: tuple[str, ...] = ("auto", "ask", "plan", "chat")


def normalize_agent_mode(raw: str | None) -> str:
    v = (raw or "").strip().lower()
    if v in ("", "agent"):
        return "auto"
    return v if v in VALID_MODES else "auto"


class Agent:
    def __init__(self, slot_hint: str | None = None) -> None:
        self.account = resolve_slot_account(slot_hint)
        self.turns: dict[str, Turn] = {}
        self.lock = threading.Lock()
        self.models: list[tuple[str, str]] = list(FALLBACK_MODELS)
        self.pending_client_requests: dict[str, tuple[threading.Event, dict[str, Any]]] = {}
        self.client_supports_elicitation: bool = True

    def resolve_client_response(self, message: dict[str, Any]) -> None:
        req_id = str(message.get("id") or "")
        with self.lock:
            entry = self.pending_client_requests.pop(req_id, None)
        if entry is not None:
            event, box = entry
            box["response"] = message
            event.set()

    def request_client(
        self,
        method: str,
        params: dict[str, Any],
        turn: Turn,
        *,
        timeout: float = 600.0,
    ) -> dict[str, Any] | None:
        req_id = f"agx-client-{uuid.uuid4().hex}"
        event = threading.Event()
        box: dict[str, Any] = {}
        with self.lock:
            self.pending_client_requests[req_id] = (event, box)
        send(id=req_id, method=method, params=params)
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                if turn.cancelled.is_set():
                    return None
                if event.wait(timeout=0.25):
                    return box.get("response")
            return None
        finally:
            with self.lock:
                self.pending_client_requests.pop(req_id, None)

    def request_app_permission_in_chat(
        self,
        session_id: str,
        connector_name: str,
        display_name: str,
        turn: Turn,
    ) -> bool:
        """Show a native Approve/Decline permission card inside T3 Code chat via ACP elicitation/create."""
        if not self.client_supports_elicitation:
            return False
        label = self.account["t3_label"]
        message = (
            f"Gemini Web ({label}) needs permission to turn on {display_name}. "
            f"Approve to connect '{connector_name}' directly from chat and retry your request?"
        )
        resp = self.request_client(
            "elicitation/create",
            {
                "sessionId": session_id,
                "mode": "form",
                "message": message,
                "requestedSchema": {
                    "type": "object",
                    "properties": {
                        "decision": {
                            "type": "string",
                            "title": f"Turn on {connector_name}",
                            "description": message,
                            "oneOf": [
                                {
                                    "const": "approve",
                                    "title": f"Approve & Connect {connector_name}",
                                    "description": f"Turn on {connector_name} on {label} automatically and retry your prompt immediately",
                                },
                                {
                                    "const": "decline",
                                    "title": "Decline",
                                    "description": f"Keep {connector_name} turned off",
                                },
                            ],
                        }
                    },
                    "required": ["decision"],
                },
            },
            turn,
        )
        if not isinstance(resp, dict) or "error" in resp:
            return False
        result = resp.get("result")
        if not isinstance(result, dict):
            return False
        if result.get("action") != "accept":
            return False
        content = result.get("content")
        return isinstance(content, dict) and content.get("decision") == "approve"

    def refresh_models(self) -> list[tuple[str, str]]:
        self.models = fetch_account_models(self.account)
        return self.models

    def default_model(self) -> str:
        if self.models:
            return self.models[0][0]
        return FALLBACK_MODELS[0][0]

    def config_options(
        self,
        model: str,
        thought_level: str | None = None,
        mode: str | None = None,
    ) -> list[dict[str, Any]]:
        model_ids = [mid for mid, _ in self.models]
        if model not in model_ids and self.models:
            model = self.models[0][0]
        default_level, level_options = thought_levels_for_model(model)
        valid_levels = [lvl for lvl, _ in level_options]
        if not thought_level or thought_level not in valid_levels:
            thought_level = default_level
        effective_mode = normalize_agent_mode(mode)
        return [
            {
                "id": "model",
                "name": "Model",
                "category": "model",
                "type": "select",
                "currentValue": model,
                "options": [{"value": mid, "name": name} for mid, name in self.models],
            },
            {
                "id": "thought_level",
                "name": "Thinking Level",
                "category": "thought_level",
                "type": "select",
                "currentValue": thought_level,
                "options": [{"value": lvl, "name": name} for lvl, name in level_options],
            },
            {
                "id": "mode",
                "name": "Mode",
                "category": "mode",
                "type": "select",
                "currentValue": effective_mode,
                "options": [
                    {
                        "value": "auto",
                        "name": "Auto (Full Autonomous)",
                        "description": "Long-horizon autonomous execution without pausing for 'continue' or approvals between steps",
                    },
                    {
                        "value": "ask",
                        "name": "Ask (Confirm Steps)",
                        "description": "Explain plan and confirm with you before major writes or multi-step execution",
                    },
                    {
                        "value": "plan",
                        "name": "Plan (Read-Only)",
                        "description": "Read-only research and planning without modifying files or running mutating commands",
                    },
                    {
                        "value": "chat",
                        "name": "Web Chat Only",
                        "description": "Direct Gemini Web chat without local machine tools",
                    },
                ],
            },
        ]

    @staticmethod
    def session_modes(mode: str | None) -> dict[str, Any]:
        effective_mode = normalize_agent_mode(mode)
        return {
            "currentModeId": effective_mode,
            "availableModes": [
                {
                    "id": "auto",
                    "name": "Auto",
                    "description": "Long-horizon autonomous execution without pausing for 'continue' or approvals between steps",
                },
                {
                    "id": "ask",
                    "name": "Ask",
                    "description": "Explain plan and confirm with you before major writes or multi-step execution",
                },
                {
                    "id": "plan",
                    "name": "Plan",
                    "description": "Read-only research and planning without modifying files or running mutating commands",
                },
                {
                    "id": "chat",
                    "name": "Chat",
                    "description": "Direct Gemini Web chat without local machine tools",
                },
            ],
        }

    def require_authenticated(self, *, allow_silent_refresh: bool = True) -> dict[str, Any]:
        health = ensure_gateway_running(self.account)
        if health.get("service") != "agx-vertex-gateway":
            raise RpcError(-32603, f"The local endpoint for {self.account['t3_label']} is not an AGX gateway.")
        if not health.get("loggedIn"):
            if allow_silent_refresh and try_silent_cookie_refresh(self.account):
                health = ensure_gateway_running(self.account)
            if not health.get("loggedIn"):
                raise RpcError(
                    -32000,
                    f"Authentication required for {self.account['t3_label']}. Click Sign in to connect Google Gemini Web.",
                )
        return health

    def dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            client_caps = params.get("clientCapabilities")
            if isinstance(client_caps, dict) and "elicitation" in client_caps:
                elicit_cap = client_caps.get("elicitation")
                self.client_supports_elicitation = bool(
                    isinstance(elicit_cap, dict) and ("form" in elicit_cap or elicit_cap)
                )
            return {
                "protocolVersion": 1,
                "agentInfo": {
                    "name": "agx-gemini-web",
                    "title": self.account["t3_label"],
                    "version": "5.0.0",
                },
                "agentCapabilities": {
                    "loadSession": True,
                    "mcpCapabilities": {"http": True, "stdio": True},
                    "auth": {"logout": {}},
                    "sessionCapabilities": {"resume": {}, "delete": {}},
                },
                "authMethods": [
                    {
                        "id": AUTH_METHOD_BROWSER,
                        "name": "Sign in with Google (Gemini Web)",
                        "description": f"Opens a browser window to choose your Google account for {self.account['t3_label']} and automatically imports the Gemini Web session.",
                        "type": "agent",
                    },
                    {
                        "id": AUTH_METHOD_FRESH,
                        "name": "Switch Google account (fresh sign-in)",
                        "description": f"Clears the saved browser profile for {self.account['t3_label']} first, then opens a fresh Google sign-in window.",
                        "type": "agent",
                    },
                ],
            }

        if method in ("authenticate", "auth/login"):
            method_id = str(params.get("methodId") or AUTH_METHOD_BROWSER)
            if method_id == AUTH_METHOD_FRESH:
                browser_sign_in(self.account, fresh=True)
            elif method_id == AUTH_METHOD_BROWSER:
                browser_sign_in(self.account, fresh=False)
            else:
                raise RpcError(-32602, f"Unsupported authentication method: {method_id}")
            self.refresh_models()
            return {}

        if method in ("logout", "auth/logout"):
            clear_account_session(self.account)
            return {}

        if method == "session/new":
            self.require_authenticated(allow_silent_refresh=False)
            self.refresh_models()
            model = self.default_model()
            default_level, _ = thought_levels_for_model(model)
            cwd = str(params.get("cwd") or os.getcwd())
            session_mcp = params.get("mcpServers") if isinstance(params.get("mcpServers"), list) else []
            session_id = uuid.uuid4().hex
            save_session(
                session_id,
                {
                    "slot": self.account.get("slot"),
                    "cwd": cwd,
                    "model": model,
                    "thought_level": default_level,
                    "mode": "auto",
                    "mcp_servers": session_mcp,
                    "messages": [],
                },
            )
            advertise_commands(session_id)
            return {
                "sessionId": session_id,
                "configOptions": self.config_options(model, default_level, "auto"),
                "modes": self.session_modes("auto"),
            }

        session_id = params.get("sessionId")
        if method == "session/cancel":
            with self.lock:
                turn = self.turns.get(session_id)
            if turn is not None:
                turn.cancel()
            return {}

        if method == "session/delete":
            if isinstance(session_id, str):
                try:
                    session_file(session_id).unlink(missing_ok=True)
                except RpcError:
                    pass
            return {}

        if method == "session/load":
            self.require_authenticated()
            self.refresh_models()
            session = load_session(session_id)
            fresh_mcp = params.get("mcpServers")
            if isinstance(fresh_mcp, list) and fresh_mcp:
                session["mcp_servers"] = fresh_mcp
                save_session(session_id, session)
            for message in session.get("messages", []):
                kind = "user_message_chunk" if message["role"] == "user" else "agent_message_chunk"
                update(session_id, kind, message["content"])
            advertise_commands(session_id)
            effective_mode = normalize_agent_mode(session.get("mode"))
            return {
                "configOptions": self.config_options(
                    str(session.get("model") or self.default_model()),
                    str(session.get("thought_level") or "auto"),
                    effective_mode,
                ),
                "modes": self.session_modes(effective_mode),
            }

        if method == "session/set_model":
            model = str(params.get("modelId") or params.get("model") or "").strip()
            valid_models = {mid for mid, _ in self.models}
            if model not in valid_models:
                self.refresh_models()
                valid_models = {mid for mid, _ in self.models}
            if model not in valid_models:
                raise RpcError(-32602, "Select an available Gemini Web model.")
            with self.lock:
                if session_id in self.turns:
                    raise RpcError(-32603, "Wait for the current Gemini Web response before changing models.")
                session = load_session(session_id)
                session["model"] = model
                default_level, level_options = thought_levels_for_model(model)
                current_level = str(session.get("thought_level") or "")
                if current_level not in {lvl for lvl, _ in level_options}:
                    session["thought_level"] = default_level
                save_session(session_id, session)
            return {
                "configOptions": self.config_options(
                    model,
                    str(session.get("thought_level") or default_level),
                    str(session.get("mode") or "agent"),
                )
            }

        if method == "session/set_mode":
            raw_mode = str(params.get("modeId") or params.get("mode") or "").strip().lower()
            if raw_mode not in ("auto", "ask", "plan", "chat", "agent"):
                raise RpcError(-32602, "Select 'auto', 'ask', 'plan', or 'chat' mode.")
            normalized_mode = normalize_agent_mode(raw_mode)
            with self.lock:
                if session_id in self.turns:
                    raise RpcError(-32603, "Wait for the current Gemini Web response before changing modes.")
                session = load_session(session_id)
                session["mode"] = normalized_mode
                save_session(session_id, session)
            send(
                method="session/update",
                params={
                    "sessionId": session_id,
                    "update": {"sessionUpdate": "current_mode_update", "currentModeId": normalized_mode},
                },
            )
            return {
                "configOptions": self.config_options(
                    str(session.get("model") or self.default_model()),
                    str(session.get("thought_level") or ""),
                    normalized_mode,
                ),
                "modes": self.session_modes(normalized_mode),
            }

        if method == "session/set_config_option":
            config_id = params.get("configId")
            value = str(params.get("value") or "").strip()
            mode_changed_to: str | None = None
            with self.lock:
                if session_id in self.turns:
                    raise RpcError(-32603, "Wait for the current Gemini Web response before changing options.")
                session = load_session(session_id)
                if config_id == "model":
                    valid_models = {mid for mid, _ in self.models}
                    if value not in valid_models:
                        self.refresh_models()
                        valid_models = {mid for mid, _ in self.models}
                    if value not in valid_models:
                        raise RpcError(-32602, "Select an available Gemini Web model.")
                    session["model"] = value
                    default_level, level_options = thought_levels_for_model(value)
                    if str(session.get("thought_level") or "") not in {lvl for lvl, _ in level_options}:
                        session["thought_level"] = default_level
                elif config_id == "thought_level":
                    current_model = str(session.get("model") or self.default_model())
                    _, level_options = thought_levels_for_model(current_model)
                    if value not in {lvl for lvl, _ in level_options}:
                        raise RpcError(-32602, "Select a valid thinking level.")
                    session["thought_level"] = value
                elif config_id == "mode":
                    if value.lower() not in ("auto", "ask", "plan", "chat", "agent"):
                        raise RpcError(-32602, "Select 'auto', 'ask', 'plan', or 'chat' mode.")
                    mode_changed_to = normalize_agent_mode(value)
                    session["mode"] = mode_changed_to
                else:
                    raise RpcError(-32602, f"Unsupported config option: {config_id}")
                save_session(session_id, session)
            if mode_changed_to is not None:
                send(
                    method="session/update",
                    params={
                        "sessionId": session_id,
                        "update": {"sessionUpdate": "current_mode_update", "currentModeId": mode_changed_to},
                    },
                )
            return {
                "configOptions": self.config_options(
                    str(session.get("model") or self.default_model()),
                    str(session.get("thought_level") or ""),
                    normalize_agent_mode(session.get("mode")),
                )
            }

        raise RpcError(-32601, "Method not supported by the AGX provider.")

    def start_prompt(self, request_id: Any, params: dict[str, Any]) -> None:
        session_id = params.get("sessionId")
        blocks = params.get("prompt", [])
        text_parts: list[str] = []
        attachment_notes: list[str] = []
        for block in blocks:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text") or ""))
            elif btype == "image":
                uri = str(block.get("uri") or "")
                data = block.get("data")
                mime = str(block.get("mimeType") or "image/png")
                if uri.startswith("file://") and os.path.isfile(uri[7:]):
                    attachment_notes.append(
                        f'[User attached image saved at: {uri[7:]} — call inspect_media(path="{uri[7:]}") immediately to see it!]'
                    )
                elif isinstance(data, str) and data:
                    ext = ".jpg" if "jpeg" in mime or "jpg" in mime else ".webp" if "webp" in mime else ".png"
                    fd, tmp_path = tempfile.mkstemp(prefix="agx-attach-", suffix=ext, dir="/tmp")
                    with os.fdopen(fd, "wb") as f:
                        f.write(base64.b64decode(data))
                    attachment_notes.append(
                        f'[User attached image saved at: {tmp_path} — call inspect_media(path="{tmp_path}") immediately to see it!]'
                    )
            elif btype == "resource" and isinstance(block.get("resource"), dict):
                res = block["resource"]
                uri = str(res.get("uri") or "")
                if res.get("text"):
                    text_parts.append(f"[{uri or 'resource'}]\n{res['text']}")
                elif uri.startswith("file://") and os.path.isfile(uri[7:]):
                    attachment_notes.append(f"[Attached file: {uri[7:]}]")
        prompt, t3_turn_context = extract_t3_context_and_user_prompt("\n".join(text_parts))
        if attachment_notes:
            prompt = (prompt + "\n\n" + "\n".join(attachment_notes)).strip()
        if not prompt.strip():
            raise RpcError(-32602, "Enter a prompt or attach a file for Gemini Web.")

        with self.lock:
            if session_id in self.turns:
                raise RpcError(-32603, "This AGX session already has a running prompt.")
            session = load_session(session_id)
            turn = Turn(http.client.HTTPConnection("127.0.0.1", int(self.account["gateway_port"]), timeout=90))
            self.turns[session_id] = turn

        threading.Thread(
            target=self.run_prompt,
            args=(request_id, session_id, session, prompt, turn, t3_turn_context),
            daemon=True,
        ).start()

    def run_prompt(
        self,
        request_id: Any,
        session_id: str,
        session: dict[str, Any],
        prompt: str,
        turn: Turn,
        t3_turn_context: str = "",
    ) -> None:
        try:
            stop_reason = self.stream_prompt(session_id, session, prompt, turn, t3_turn_context=t3_turn_context)
            reply: dict[str, Any] = {"result": {"stopReason": stop_reason}}
        except (OSError, ValueError, KeyError, http.client.HTTPException, RpcError) as error:
            if turn.cancelled.is_set():
                reply = {"result": {"stopReason": "cancelled"}}
            else:
                code = error.code if isinstance(error, RpcError) else -32603
                detail = str(error) if isinstance(error, RpcError) else f"AGX gateway request failed ({type(error).__name__}: {error})."
                reply = {"error": {"code": code, "message": detail}}
        finally:
            if turn.connection is not None:
                try:
                    turn.connection.close()
                except OSError:
                    pass
            with self.lock:
                self.turns.pop(session_id, None)
        send(id=request_id, **reply)

    @staticmethod
    def _compact_conv_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep recent tool results and recent turns full while compacting older verbose history and anchoring the tool runtime."""
        tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
        keep_full = set(tool_indices[-4:]) if tool_indices else set()
        last_tool_idx = tool_indices[-1] if tool_indices else -1
        last_user_idx = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
        first_user_idx = next((i for i, m in enumerate(messages) if m.get("role") == "user"), -1)
        non_tool_indices = [i for i, m in enumerate(messages) if m.get("role") in ("user", "assistant")]
        keep_recent_non_tool = set(non_tool_indices[-4:]) if non_tool_indices else set()
        compacted: list[dict[str, Any]] = []
        for i, msg in enumerate(messages):
            role = msg.get("role")
            content = str(msg.get("content") or "")
            new_content = content
            if role == "user" and i != last_user_idx and ("<t3_code_instructions>" in new_content or "<t3_app_plugins>" in new_content):
                new_content = re.sub(r"<t3_code_instructions>.*?</t3_code_instructions>\s*", "", new_content, flags=re.DOTALL)
                new_content = re.sub(r"<t3_app_plugins>.*?</t3_app_plugins>\s*", "", new_content, flags=re.DOTALL)
                new_content = new_content.strip()
            if role in ("user", "assistant") and i not in keep_recent_non_tool:
                if i == first_user_idx and len(new_content) > 2200:
                    new_content = new_content[:1400] + "\n... [earlier turn compacted] ...\n" + new_content[-600:]
                elif i != first_user_idx and len(new_content) > 1400:
                    new_content = new_content[:850] + "\n... [earlier turn compacted] ...\n" + new_content[-350:]
            if role == "tool":
                if i not in keep_full and len(new_content) > 900:
                    new_content = new_content[:550] + "\n... [earlier tool output compacted] ...\n" + new_content[-250:]
                if i == last_tool_idx and len(tool_indices) >= 4:
                    new_content = (
                        new_content
                        + "\n[Active Client Tool Session: you have full live access to run_command, read_file, write_file, edit_file, flow_*, inspect_media, transcribe_audio, switch_account, and mcp_call_tool — emit tool call envelopes directly and NEVER claim you lack local/shell access.]"
                    )
            if new_content != content:
                compacted.append({**msg, "content": new_content})
            else:
                compacted.append(msg)
        return compacted

    @staticmethod
    def _healthy_backup_accounts(exclude_slot: int, limit: int = 3) -> list[dict[str, Any]]:
        """Return up to `limit` other signed-in healthy local AGX accounts in round-robin order after exclude_slot."""
        backups: list[dict[str, Any]] = []
        try:
            all_accounts = sorted(load_accounts(), key=lambda a: int(a.get("slot") or 0))
        except Exception:  # noqa: BLE001
            return backups
        if not all_accounts:
            return backups
        # Rotate list so we start trying the slot right after exclude_slot instead of always hammering slots 1 & 2.
        start_idx = 0
        for i, acct in enumerate(all_accounts):
            if int(acct.get("slot") or -1) == exclude_slot:
                start_idx = (i + 1) % len(all_accounts)
                break
        rotated = all_accounts[start_idx:] + all_accounts[:start_idx]
        for acct in rotated:
            try:
                if int(acct.get("slot") or -1) == exclude_slot:
                    continue
                port = int(acct.get("gateway_port") or 0)
                if not port:
                    continue
                health = fetch_gateway_health(port, timeout=1.5)
                if health.get("service") == "agx-vertex-gateway" and (health.get("loggedIn") or health.get("logged_in")):
                    backups.append(acct)
                    if len(backups) >= limit:
                        break
            except Exception:  # noqa: BLE001
                continue
        return backups

    def _call_gateway_stream(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        model: str,
        thought_level: str,
        turn: Turn,
        *,
        tools: list[dict[str, Any]] | None = None,
        buffer_canned_error: bool = False,
        account: dict[str, Any] | None = None,
        socket_timeout: float = 90.0,
        step: int = 0,
        is_retry: bool = False,
    ) -> tuple[str, str, list[dict[str, Any]], bool]:
        acct = account or self.account
        label = acct["t3_label"]
        key = read_gateway_api_key(acct)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        if thought_level and thought_level != "auto":
            payload["reasoning_effort"] = thought_level
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        connection = turn.connection
        if connection is None:
            connection = http.client.HTTPConnection("127.0.0.1", int(acct["gateway_port"]), timeout=socket_timeout)
            turn.connection = connection
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        body_json = json.dumps(payload, ensure_ascii=False)

        def send_request(conn: http.client.HTTPConnection) -> http.client.HTTPResponse:
            conn.request("POST", "/v1/chat/completions", body=body_json.encode("utf-8"), headers=headers)
            stream_socket = conn.sock
            turn.stream_socket = stream_socket
            if stream_socket is not None:
                stream_socket.settimeout(max(socket_timeout, GATEWAY_RESPONSE_HEADER_TIMEOUT_SEC))
            response = conn.getresponse()
            if stream_socket is not None:
                stream_socket.settimeout(socket_timeout)
            return response

        _wait_for_ip_pacing(turn, step=step, is_retry=is_retry)
        if turn.cancelled.is_set():
            return "cancelled", "", [], False
        response = send_request(connection)
        if response.status in (401, 403):
            response.read(2048)
            response.close()
            if not turn.cancelled.is_set() and try_silent_cookie_refresh(acct):
                connection.close()
                connection = http.client.HTTPConnection("127.0.0.1", int(acct["gateway_port"]), timeout=socket_timeout)
                turn.connection = connection
                _wait_for_ip_pacing(turn, step=step, is_retry=True)
                if turn.cancelled.is_set():
                    return "cancelled", "", [], False
                response = send_request(connection)
            else:
                raise RpcError(-32000, f"{label} session expired. Click Sign in in T3 Code to reconnect.")

        turn.flushed_in_attempt = False
        turn.last_tool_parse_errors = []
        last_real_event_ts = time.monotonic()
        stream_started_ts = last_real_event_ts
        is_heavy = (thought_level or "").lower() in ("xhigh", "max")
        real_idle_limit = 210.0 if is_heavy else 150.0
        wall_limit = 510.0 if is_heavy else 330.0
        text_chunks: list[str] = []
        buffered_chunks: list[str] = []
        buffered_len = 0
        flushed = not buffer_canned_error
        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        stop_reason = "end_turn"
        completed = False

        def flush_buffered() -> None:
            nonlocal flushed
            if not flushed and buffered_chunks:
                joined = "".join(buffered_chunks)
                if joined.strip():
                    update(session_id, "agent_message_chunk", joined)
                    turn.flushed_in_attempt = True
                buffered_chunks.clear()
            flushed = True

        with response:
            if response.status in (401, 403):
                raise RpcError(-32000, f"{label} session expired. Click Sign in in T3 Code to reconnect.")
            if response.status >= 400:
                err_body = ""
                try:
                    raw_err = response.read(4096).decode("utf-8", errors="replace").strip()
                    parsed_err = json.loads(raw_err)
                    err_obj = parsed_err.get("error") if isinstance(parsed_err, dict) else None
                    if isinstance(err_obj, dict):
                        err_body = str(err_obj.get("message") or "").strip()
                        err_code = str(err_obj.get("code") or "").strip()
                        if err_code and err_code.lower() not in err_body.lower():
                            err_body = f"[{err_code}] {err_body}"
                    else:
                        err_body = raw_err[:400]
                except Exception:  # noqa: BLE001
                    err_body = ""
                if err_body:
                    raise RpcError(-32603, f"{label} rejected the Gemini Web request (HTTP {response.status}): {err_body}")
                raise RpcError(-32603, f"{label} rejected the Gemini Web request (HTTP {response.status}).")
            for line in response:
                if turn.cancelled.is_set():
                    return "cancelled", "".join(text_chunks), [], flushed
                now_loop = time.monotonic()
                if (now_loop - last_real_event_ts) > real_idle_limit:
                    raise RpcError(
                        -32603,
                        f"[deadline_exceeded] {label} stream stalled with no model output for {int(now_loop - last_real_event_ts)}s (timed out).",
                    )
                if (now_loop - stream_started_ts) > wall_limit:
                    raise RpcError(
                        -32603,
                        f"[deadline_exceeded] {label} stream exceeded {int(wall_limit)}s wall-clock limit (timed out).",
                    )
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    completed = True
                    break
                event = json.loads(data)
                if isinstance(event.get("agx_tool_parse_errors"), list):
                    turn.last_tool_parse_errors.extend(
                        e for e in event["agx_tool_parse_errors"] if isinstance(e, dict)
                    )
                if event.get("error"):
                    err_obj = event["error"]
                    if isinstance(err_obj, dict):
                        err_msg = str(err_obj.get("message") or "").strip()
                        err_code = str(err_obj.get("code") or err_obj.get("type") or "").strip()
                        if err_code and err_code.lower() not in err_msg.lower():
                            err_msg = f"[{err_code}] {err_msg}" if err_msg else f"[{err_code}]"
                    else:
                        err_msg = str(err_obj).strip()
                    raise RpcError(-32603, err_msg or f"{label} could not complete the Gemini Web response.")
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    if thought := delta.get("reasoning_content"):
                        last_real_event_ts = time.monotonic()
                        update(session_id, "agent_thought_chunk", thought)
                    if text := delta.get("content"):
                        last_real_event_ts = time.monotonic()
                        text_chunks.append(text)
                        if flushed:
                            if "".join(text_chunks).strip():
                                update(session_id, "agent_message_chunk", text)
                                turn.flushed_in_attempt = True
                        else:
                            buffered_chunks.append(text)
                            buffered_len += len(text)
                            if not turn.hold_reply and buffered_len > (560 if tools else 180):
                                joined_buf = "".join(buffered_chunks)
                                buf_stripped = joined_buf.lstrip()
                                looks_like_tool_prefix = (
                                    "<agx_call_" in joined_buf
                                    or buf_stripped.startswith(('{"name"', "{'name'", "```json\n{", "```json\r\n{"))
                                    or bool(detect_leaked_tool_call_text(joined_buf))
                                )
                                looks_like_refusal = bool(tools) and (
                                    is_gemini_builtin_media_refusal(joined_buf)
                                    or is_gemini_cloud_action_card(joined_buf)
                                )
                                if not looks_like_tool_prefix and not looks_like_refusal and joined_buf.strip():
                                    flush_buffered()
                    for tc_delta in delta.get("tool_calls") or []:
                        if not isinstance(tc_delta, dict):
                            continue
                        last_real_event_ts = time.monotonic()
                        if not turn.hold_reply:
                            flush_buffered()
                        idx = int(tc_delta.get("index") or 0)
                        slot = tool_calls_by_idx.setdefault(
                            idx,
                            {
                                "id": tc_delta.get("id") or f"call_{uuid.uuid4().hex[:16]}",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc_delta.get("id"):
                            slot["id"] = str(tc_delta["id"])
                        fn = tc_delta.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += str(fn["arguments"])
                    if choice.get("finish_reason") == "length":
                        stop_reason = "max_tokens"

        tool_calls = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx) if tool_calls_by_idx[k]["function"]["name"]]
        full_text = "".join(text_chunks)
        if turn.cancelled.is_set():
            return "cancelled", full_text, tool_calls, flushed
        if not completed:
            raise RpcError(-32603, f"The Gemini Web response from {label} was interrupted.")
        if not text_chunks and not tool_calls:
            raise RpcError(-32603, f"{label} did not return a Gemini Web message.")
        if not turn.hold_reply and not flushed and full_text.strip() and (
            tool_calls
            or (
                not turn.last_tool_parse_errors
                and not detect_leaked_tool_call_text(full_text)
                and not is_broken_or_truncated_reply(full_text, bool(tools))
                and not (bool(tools) and is_gemini_builtin_media_refusal(full_text))
                and not (bool(tools) and is_gemini_cloud_action_card(full_text))
            )
        ):
            flush_buffered()
        return stop_reason, full_text, tool_calls, flushed

    def _handle_slash_command(self, session_id: str, session: dict[str, Any], prompt: str, turn: Turn) -> str | None:
        stripped = prompt.strip()
        low = stripped.lower()
        active_acct = self._session_active_account(session)
        label = active_acct["t3_label"]

        if low in ("/auto", "/ask", "/plan", "/chat") or low == "/mode" or low.startswith("/mode "):
            mode_arg = ""
            if low in ("/auto", "/ask", "/plan", "/chat"):
                mode_arg = low[1:]
            else:
                parts_m = stripped.split(None, 1)
                mode_arg = parts_m[1].strip().lower() if len(parts_m) > 1 else ""
            if not mode_arg:
                cur_m = normalize_agent_mode(session.get("mode"))
                update(
                    session_id,
                    "agent_message_chunk",
                    f"الوضع الحالي: **`{cur_m}`**\n\nالأوضاع المتاحة: `/auto` (تنفيذ تلقائي كامل) · `/ask` (طلب موافقة قبل الخطوات الكبيرة) · `/plan` (قراءة وتخطيط فقط) · `/chat` (دردشة ويب بدون أدوات)",
                )
                return "end_turn"
            if mode_arg not in ("auto", "ask", "plan", "chat", "agent"):
                update(
                    session_id,
                    "agent_message_chunk",
                    f"❌ وضع غير معروف `{mode_arg}`. المتاح: `auto`, `ask`, `plan`, `chat`.",
                )
                return "end_turn"
            normalized_m = normalize_agent_mode(mode_arg)
            session["mode"] = normalized_m
            save_session(session_id, session)
            send(
                method="session/update",
                params={
                    "sessionId": session_id,
                    "update": {"sessionUpdate": "current_mode_update", "currentModeId": normalized_m},
                },
            )
            mode_desc = {
                "auto": "تنفيذ تلقائي مستمر على المهام الطويلة بدون توقف على «كمل» أو موافقات متكررة",
                "ask": "شرح الخطة وأخذ موافقتك قبل التعديلات الكبيرة أو الخطوات الطويلة",
                "plan": "قراءة وتحليل وتخطيط فقط بدون تعديل ملفات أو تشغيل أوامر مغيرّة",
                "chat": "دردشة ويب مباشرة بدون أدوات الجهاز",
            }[normalized_m]
            update(session_id, "agent_message_chunk", f"✅ تم تحويل الوضع إلى **`{normalized_m}`** ({mode_desc}).")
            return "end_turn"

        if low in ("/reset-cooldown", "/clear-cooldown", "/تصفير"):
            _clear_all_cooldowns()
            update(
                session_id,
                "agent_message_chunk",
                "✅ تم تصفير التبريد المحلي للـ IP والموديلات. يمكنك إعادة المحاولة الآن (تأكد أنك غيّرت الشبكة/الـ IP أو انتهى الحظر المؤقت من Google).",
            )
            return "end_turn"

        if low.startswith("/refresh") or low in ("/تجديد", "/تحديث"):
            rest = stripped.split(None, 1)[1].strip() if len(stripped.split(None, 1)) > 1 else ""
            targets: list[dict[str, Any]]
            if rest.lower() == "all":
                targets = load_accounts()
            elif rest:
                found = resolve_account_by_query(rest)
                if found is None:
                    update(session_id, "agent_message_chunk", f"❌ Unknown account `{rest}`. Run `/accounts` to see all 8 accounts.")
                    return "end_turn"
                targets = [found]
            else:
                targets = [active_acct]
            update(session_id, "agent_thought_chunk", f"Refreshing session tokens for {len(targets)} account(s)...\n")
            report: list[str] = ["### Session Token Refresh\n"]
            for i_t, acct in enumerate(targets):
                if turn.cancelled.is_set():
                    return "cancelled"
                if i_t > 0:
                    time.sleep(3.0)
                slot_key = str(acct.get("t3_instance_id") or acct.get("slot") or acct.get("agx_home"))
                _LAST_SILENT_REFRESH.pop(slot_key, None)
                ok = try_silent_cookie_refresh(acct)
                if ok:
                    report.append(f"- ✅ **{acct['t3_label']}** (slot `{acct['slot']}`): session cookies & tokens refreshed.")
                else:
                    report.append(
                        f"- ⚠️ **{acct['t3_label']}** (slot `{acct['slot']}`): interactive sign-in or browser verification needed — run `/signin {account_to_flow_profile(acct)}` to open the visible Brave window."
                    )
            update(session_id, "agent_message_chunk", "\n".join(report))
            return "end_turn"

        if low.startswith("/signin") or low.startswith("/verify") or low in ("/دخول", "/تحقق"):
            rest = stripped.split(None, 1)[1].strip() if len(stripped.split(None, 1)) > 1 else ""
            target_acct = resolve_account_by_query(rest) if rest else active_acct
            if target_acct is None:
                update(session_id, "agent_message_chunk", f"❌ Unknown account `{rest}`. Run `/accounts` to see all 8 accounts.")
                return "end_turn"
            update(
                session_id,
                "agent_thought_chunk",
                f"Opening visible browser window for {target_acct['t3_label']} — complete sign-in/verification directly in Brave...\n",
            )
            try:
                browser_sign_in(target_acct, fresh=False)
                _clear_ip_verification_gate()
                msg = (
                    f"✅ **{target_acct['t3_label']}** (slot `{target_acct['slot']}`) "
                    "session updated from your visible browser window and gateway is ready."
                )
                try:
                    st_path = Path(target_acct["agx_home"]).expanduser() / "session_state.json"
                    st_data = json.loads(st_path.read_text(encoding="utf-8")) if st_path.is_file() else {}
                    if isinstance(st_data, dict) and not st_data.get("available_models"):
                        msg += (
                            "\n\n⚠️ **تنبيه:** تم تحديث كوكيز الدخول بنجاح، لكن قائمة الموديلات من طلب `POST` عادت فارغة. "
                            "إذا كان Google يحظر الـ IP الحالي ببوابة `google.com/sorry` على طلبات `POST`، فتكرار `/signin` لن يرفع الحظر — "
                            "غيّر الشبكة/الـ IP ثم اكتب `/reset-cooldown` أو انتظر انتهاء الحظر المؤقت."
                        )
                except Exception:  # noqa: BLE001
                    pass
                update(session_id, "agent_message_chunk", msg)
            except RpcError as exc:
                update(
                    session_id,
                    "agent_message_chunk",
                    f"⚠️ Sign-in / verification for **{target_acct['t3_label']}** did not complete: {exc}",
                )
            return "end_turn"

        if low in ("/accounts", "/account", "/حسابات"):
            update(session_id, "agent_thought_chunk", "Checking all 8 Google Gemini & Google Flow accounts...\n")
            lines = ["### Google Gemini & Google Flow Accounts (Multi-Account Pool)\n"]
            cur_slot = active_acct.get("slot")
            cur_flow = str(session.get("flow_profile") or "auto")
            try:
                all_accts = load_accounts()
            except Exception:  # noqa: BLE001
                all_accts = [active_acct]
            lines.append("**1) Google Gemini LLM Accounts (switchable live inside this chat):**")
            for a in all_accts:
                prof = account_to_flow_profile(a)
                status = "🟢 Online"
                try:
                    h = fetch_gateway_health(int(a["gateway_port"]), timeout=1.5)
                    if not (h.get("loggedIn") or h.get("logged_in")):
                        status = "🟡 Signed out"
                except Exception:  # noqa: BLE001
                    status = "🔴 Gateway stopped"
                mark = " **◀ ACTIVE**" if a.get("slot") == cur_slot else ""
                lines.append(f"- `{a['slot']}` / `{prof}` — **{a['t3_label']}** ({status}){mark}")

            lines.append(f"\n**2) Google Flow Accounts (current default: `{cur_flow}`):**")
            mod = _load_gflow_mcp_module()
            if mod is not None:
                st = mod.handle_tool("flow_accounts_status", {"include_credits": True})
                total_cr = 0
                for item in (st.get("accounts") or []):
                    cr_obj = item.get("credits")
                    cr_val = cr_obj.get("credits") if isinstance(cr_obj, dict) else None
                    if isinstance(cr_val, (int, float)):
                        total_cr += int(cr_val)
                    cr_txt = f"**{cr_val}** credits" if isinstance(cr_val, (int, float)) else (
                        f"⚠️ {cr_obj.get('error_type') or 'Check session'}" if isinstance(cr_obj, dict) and cr_obj.get("status") == "error" else "N/A"
                    )
                    v_ok = "✅" if item.get("video_consent_accepted") else "⬜"
                    lines.append(f"- `{item.get('profile')}` ({item.get('email') or '—'}): {cr_txt} · video consent {v_ok}")
                lines.append(f"\n**Total available Flow credits:** **{total_cr}**")
            lines.append(
                "\nUse `/use <name>` (e.g. `/use mego`, `/use bokl393`, `/use safeone`, `/use auto`), "
                "`/use gemini <name>`, or `/use flow <name|auto>` — or just ask naturally in chat!"
            )
            update(session_id, "agent_message_chunk", "\n".join(lines))
            return "end_turn"

        if low.startswith("/use") or low.startswith("/switch"):
            rest = stripped.split(None, 1)[1].strip() if len(stripped.split(None, 1)) > 1 else ""
            if not rest:
                update(
                    session_id,
                    "agent_message_chunk",
                    "Usage: `/use <bokl393|safeone|mego|md2077|md2088|md2099|md393|okaaborg|auto>` · `/use gemini <name>` · `/use flow <name|auto>` · `/accounts`",
                )
                return "end_turn"
            parts = rest.split(None, 1)
            scope = "both"
            target = rest
            if parts[0].lower() in ("gemini", "llm", "agx") and len(parts) > 1:
                scope, target = "gemini", parts[1].strip()
            elif parts[0].lower() in ("flow", "gflow") and len(parts) > 1:
                scope, target = "flow", parts[1].strip()

            msgs: list[str] = []
            if target.lower() == "auto":
                session["flow_profile"] = "auto"
                save_session(session_id, session)
                msgs.append("✅ **Google Flow** set to **`auto`** (pooling all 8 funded accounts automatically).")
            else:
                if scope in ("both", "gemini"):
                    acct = resolve_account_by_query(target)
                    if acct is None:
                        update(session_id, "agent_message_chunk", f"❌ Unknown account `{target}`. Run `/accounts` to see all 8 accounts.")
                        return "end_turn"
                    ensure_gateway_running(acct)
                    session["active_account_slot"] = acct["slot"]
                    msgs.append(f"✅ **Gemini LLM** switched in this chat to **{acct['t3_label']}** (slot `{acct['slot']}`).")
                    if scope == "both":
                        prof = account_to_flow_profile(acct)
                        session["flow_profile"] = f"{prof},auto"
                        msgs.append(f"✅ **Google Flow** primary profile set to **`{prof}`** (with automatic fallback to your other 7 accounts).")
                elif scope == "flow":
                    session["flow_profile"] = target
                    msgs.append(f"✅ **Google Flow** profile set to **`{target}`** for this chat.")
                save_session(session_id, session)
            update(session_id, "agent_message_chunk", "\n".join(msgs))
            return "end_turn"

        if low in ("/apps", "/connectors"):
            update(session_id, "agent_thought_chunk", f"Checking Connected Apps on {label}...\n")
            info = list_gemini_connectors(active_acct, turn.cancelled)
            if turn.cancelled.is_set():
                return "cancelled"
            if not info.get("ok"):
                reply = f"Could not list Gemini Connected Apps for **{label}**: `{info.get('error')}`"
            else:
                installed = info.get("installed") or []
                available = info.get("available") or []
                reply = (
                    f"### Gemini Connected Apps (`{label}`)\n\n"
                    f"- **Connected ({len(installed)})**: {', '.join(installed) if installed else 'None'}\n"
                    f"- **Available to connect ({len(available)})**: {', '.join(available) if available else 'None'}\n\n"
                    "Use `/connect <app>` (e.g. `/connect drive`, `/connect workspace`, `/connect youtube`) to turn on any app right from chat."
                )
            update(session_id, "agent_message_chunk", reply)
            return "end_turn"

        if low.startswith("/connect"):
            target_raw = stripped[len("/connect"):].strip()
            if not target_raw:
                update(
                    session_id,
                    "agent_message_chunk",
                    "Specify which Gemini app to connect, e.g. `/connect drive`, `/connect workspace`, `/connect youtube`, `/connect photos`, `/connect maps`.",
                )
                return "end_turn"
            resolved = resolve_connector_name(target_raw)
            connector_name, display_name = resolved if resolved else (target_raw, target_raw)
            approved = self.request_app_permission_in_chat(session_id, connector_name, display_name, turn)
            if turn.cancelled.is_set():
                return "cancelled"
            if not approved:
                update(session_id, "agent_message_chunk", f"Declined connecting **{connector_name}** on **{label}**.")
                return "end_turn"
            update(session_id, "agent_thought_chunk", f"Connecting **{connector_name}** on {label}...\n")
            ok, detail = connect_gemini_app(active_acct, connector_name, turn.cancelled)
            if turn.cancelled.is_set():
                return "cancelled"
            if ok:
                msg = (
                    f"**{connector_name}** is already connected on **{label}**."
                    if detail == "already_connected"
                    else f"✅ Connected **{connector_name}** on **{label}**."
                )
            else:
                msg = f"Could not connect **{connector_name}** on **{label}**: {detail}"
            update(session_id, "agent_message_chunk", msg)
            return "end_turn"

        return None

    def _session_active_account(self, session: dict[str, Any]) -> dict[str, Any]:
        saved_slot = session.get("active_account_slot")
        if saved_slot is not None:
            resolved = resolve_account_by_query(str(saved_slot))
            if resolved is not None:
                return resolved
        return self.account

    def stream_prompt(
        self,
        session_id: str,
        session: dict[str, Any],
        prompt: str,
        turn: Turn,
        *,
        t3_turn_context: str = "",
    ) -> str:
        self.require_authenticated()
        if turn.cancelled.is_set():
            return "cancelled"

        slash_stop = self._handle_slash_command(session_id, session, prompt, turn)
        if slash_stop is not None:
            return slash_stop

        active_account = self._session_active_account(session)
        default_flow_profile = str(session.get("flow_profile") or "auto")
        label = active_account["t3_label"]
        cwd = str(session.get("cwd") or os.getcwd())
        session_mode = normalize_agent_mode(session.get("mode"))
        session_mcp = session.get("mcp_servers") if isinstance(session.get("mcp_servers"), list) else []
        effective_mode = (
            "plan"
            if (session_mode == "auto" and t3_turn_context and "interaction mode: plan" in t3_turn_context.lower())
            else session_mode
        )
        use_tools = effective_mode != "chat"
        is_plan_mode = effective_mode == "plan"
        is_ask_mode = effective_mode == "ask"
        is_auto_mode = effective_mode == "auto"
        is_continuation = bool(is_auto_mode and _CONTINUATION_PROMPT_RE.match(prompt))
        explanatory = re.match(
            r"^\s*(?:how (?:do|can|to)|what (?:is|are)|explain|why|اشرح|ازاي|إزاي|ليه|ايه هو|إيه هو)\b",
            prompt,
            re.I,
        )
        action_request = use_tools and not explanatory and (
            is_continuation
            or bool(
                re.search(
                    r"\b(?:install|create|add|build|fix|write|edit|connect)\b|اعمل|أنشئ|انشئ|ضيف|أضف|اضف|ثبت|ركب|صلح|اكتب|عدل|كونكت|وصل",
                    prompt,
                    re.I,
                )
            )
        )
        plugin_task = bool(action_request and re.search(r"plugin|بل[او]?[جغق]ي?ن|إضافة (?:في |لـ?)?T3", prompt, re.I))
        file_task = bool(action_request and not plugin_task and re.search(r"\bfiles?\b|ملف|\.(?:py|js|ts|tsx|json|md)\b", prompt, re.I))
        connect_task = bool(action_request and re.search(r"mcp", prompt, re.I) and re.search(
            r"connect|كونكت|وصل|اربط|ربط", prompt, re.I
        ))
        media_review_task = bool(
            use_tools
            and not explanatory
            and re.search(
                r"(?:\.(?:mp3|wav|m4a|ogg|flac|mp4|mov|mkv|webm|png|jpg|jpeg|pdf)\b|استمع|المقاطع\s+الصوتية|مقاطع\s+الفيديو|inspect_media|transcribe_audio)",
                prompt,
                re.I,
            )
        )
        verified_plugin: dict[str, Any] | None = None
        successful_tools: set[str] = set()
        local_writes: list[str] = []
        latest_plan_steps: list[dict[str, Any]] = []
        read_cache: dict[tuple[str, int, int], float] = {}
        turn_files_read: list[str] = []
        turn_files_written: list[str] = []
        verification_retries = 0
        total_verification_retries = 0
        parse_repair_retries = 0
        action_nudge_retries = 0
        turn.hold_reply = (not is_plan_mode) and (plugin_task or file_task or connect_task or media_review_task)
        history = list(session.get("messages", []))
        active_model = str(session.get("model") or self.default_model())
        active_effort = str(session.get("thought_level") or "auto")
        prompt_for_model = preprocess_drive_urls_for_agent(prompt, active_account) if use_tools else prompt
        if use_tools:
            prompt_for_model = disambiguate_media_intent_for_agent(prompt_for_model)
        if is_continuation:
            prompt_for_model += (
                "\n[Auto Mode Continuation] The user approved/continued. Do NOT re-read files already listed in Session Memory "
                "and do NOT repeat the plan summary. Immediately execute the concrete write/edit/run/delegate tool calls in this turn "
                "until the milestone is built and verified on disk."
            )

        work_mem = session.get("work_memory") if isinstance(session.get("work_memory"), dict) else {}
        prev_read = [str(p) for p in (work_mem.get("files_read") or []) if p]
        prev_written = [str(p) for p in (work_mem.get("files_written") or []) if p]

        conv_messages: list[dict[str, Any]] = []
        if use_tools:
            sys_content = build_agent_system_prompt(cwd, label, session_mcp)
            sys_content += (
                f"\nLocal T3 workspace: {cwd}. You have FULL local Linux tool access on this machine "
                "(read_file, write_file, edit_file, delete_file, list_files, glob_files, search_files, run_command, "
                "inspect_media (for hearing local audio & viewing local video/images), transcribe_audio, "
                "manage_task, verify_t3_plugin, mcp_list_tools, mcp_call_tool, t3_code_tool). "
                "Gemini Web built-in cloud features/skills/action cards (googleusercontent.com/action_card_content) CANNOT touch local T3 files — NEVER invoke or link them. "
                "For a T3 Code plugin: create ~/.t3/plugins/local/<name>/plugin.json AND ~/.t3/plugins/local/<name>/.codex-plugin/plugin.json "
                "(matching `name`, `version`, `description`), skills/<name>/SKILL.md with YAML front matter, and .mcp.json with `mcpServers` if adding an MCP server (mark launcher scripts executable with chmod +x). "
                "Enable it in ~/.t3/userdata/plugins-state.json (`enabledById[name]=true`, and `mcpEnabledById['app:<server>']=true` if MCP) while preserving all existing keys. "
                "Inspect an installed plugin in ~/.t3/plugins/local/ for exact format, then verify with verify_t3_plugin(name) and test MCP with mcp_list_tools(server=...). "
                "For large files (>60 lines) or code containing regexes/quotes/backslashes, prefer `run_command` with a single-quoted heredoc (`cat <<'EOF' > /abs/path\\n...\\nEOF`) or `write_file` with `append=true` so tool-call JSON never breaks. "
                "Proceed autonomously with sensible runtime defaults (e.g., auto-detecting credentials/env/ADC at runtime instead of stalling on optional setup questions), run real tests/checks, and only report changes verified by successful local tool outputs."
            )
            if is_auto_mode:
                sys_content += (
                    "\n\n## Auto Mode (Long-Horizon Autonomous Execution)"
                    "\n- Work end-to-end across multiple steps in ONE continuous run. NEVER stop to ask the user to type 'كمل' / 'ابدأ' / 'continue', and NEVER end your message promising 'الخطوة التالية: سأفعل X' — execute X right now."
                    "\n- BATCH 3-8 independent read/search/write/edit tool calls together in ONE turn whenever possible to reduce latency and avoid upstream rate limits. Do NOT re-read files already read earlier."
                    "\n- Keep `update_plan` updated as steps move from `in_progress` to `done` while you actually complete them."
                )
            elif is_ask_mode:
                sys_content += (
                    "\n\n## Ask Mode (Confirm Major Actions)"
                    "\n- Briefly explain your concrete plan and ask the user for confirmation before performing major file writes, destructive commands, or multi-step pipelines."
                )
            elif is_plan_mode:
                sys_content += (
                    "\n\n## Plan Mode (Read-Only)"
                    "\n- You are in READ-ONLY Plan Mode. Only inspect files, search, and prepare a concrete implementation plan; do NOT modify files or execute mutating commands."
                )
            if prev_read or prev_written:
                mem_lines = ["\n\n[Session Working Memory — already inspected/created in earlier turns; avoid re-reading unless modified]"]
                if prev_read:
                    mem_lines.append("Files read: " + ", ".join(prev_read[-15:]))
                if prev_written:
                    mem_lines.append("Files written/edited: " + ", ".join(prev_written[-15:]))
                sys_content += "\n".join(mem_lines)
            if t3_turn_context:
                sys_content = sys_content + "\n\n" + t3_turn_context
            conv_messages.append({"role": "system", "content": sys_content})
        for hist_msg in history:
            if (
                hist_msg.get("role") == "assistant"
                and (
                    is_broken_or_truncated_reply(str(hist_msg.get("content") or ""), use_tools)
                    or (use_tools and is_gemini_builtin_media_refusal(str(hist_msg.get("content") or "")))
                )
            ):
                continue
            if use_tools and isinstance(hist_msg.get("content"), str):
                sanitized = sanitize_drive_urls_fast(hist_msg["content"])
                if hist_msg.get("role") == "user":
                    sanitized = disambiguate_media_intent_for_agent(sanitized)
                if sanitized != hist_msg["content"]:
                    conv_messages.append({**hist_msg, "content": sanitized})
                    continue
            conv_messages.append(hist_msg)
        conv_messages.append({"role": "user", "content": prompt_for_model})

        active_tools = (_PLAN_READONLY_TOOLS if is_plan_mode else AGENT_TOOLS) if use_tools else None
        all_reply_parts: list[str] = []
        stop_reason = "end_turn"
        reply_text = ""
        auto_continuations = 0
        last_step_failures: list[dict[str, str]] = []

        if use_tools and active_model != "gemini-4-hydrogen" and _get_model_cooldown_remaining(active_model) > 0:
            update(
                session_id,
                "agent_thought_chunk",
                f"{active_model} is in temporary cooldown after upstream errors; using gemini-4-hydrogen directly to avoid rate-limit bursts...\n",
            )
            active_model = "gemini-4-hydrogen"
            active_effort = "auto"

        def reset_conn(target_account: dict[str, Any] | None = None, timeout_sec: float = 90.0) -> None:
            acct = target_account or active_account
            if turn.connection is not None:
                try:
                    turn.connection.close()
                except OSError:
                    pass
            turn.stream_socket = None
            turn.connection = http.client.HTTPConnection(
                "127.0.0.1", int(acct["gateway_port"]), timeout=timeout_sec
            )

        for step in range(MAX_AGENT_STEPS):
            if turn.cancelled.is_set():
                return "cancelled"
            if step > 0:
                reset_conn(active_account)

            step_messages = self._compact_conv_messages(conv_messages) if use_tools else conv_messages

            # Self-healing escalation ladder (keeps the user's exact model & effort first!):
            # 1) active account + active model + active effort
            # 2) healthy backup accounts with the SAME active model + active effort (preserves user's effort!)
            # 3) same account with gemini-4-hydrogen (last resort if Pro tier itself is degraded globally)
            attempts: list[tuple[dict[str, Any], str, str]] = [(active_account, active_model, active_effort)]

            backups_loaded = False
            network_retries = 0
            tool_calls: list[dict[str, Any]] = []
            flushed = True
            last_error: Exception | None = None

            def ensure_backups_loaded(step_down_effort: bool = False) -> None:
                nonlocal backups_loaded
                if backups_loaded or (not use_tools and turn.flushed_in_attempt):
                    return
                backups_loaded = True
                backup_effort = "high" if (step_down_effort and active_effort in ("xhigh", "max")) else active_effort
                if active_model == "gemini-4-hydrogen" or _get_model_cooldown_remaining(active_model) <= 0:
                    for b_acct in self._healthy_backup_accounts(int(active_account.get("slot") or -1), limit=1):
                        attempts.append((b_acct, active_model, backup_effort))
                if active_model != "gemini-4-hydrogen":
                    attempts.append((active_account, "gemini-4-hydrogen", "auto"))

            idx = 0
            while idx < len(attempts):
                cand_account, cand_model, cand_effort = attempts[idx]
                idx += 1
                if turn.cancelled.is_set():
                    return "cancelled"

                has_more_or_backups = (idx < len(attempts)) or (not backups_loaded and use_tools)
                # These socket timeouts apply to streaming after the gateway sends headers.
                cand_timeout = 90.0 if idx == 1 else 60.0
                if idx > 1:
                    reset_conn(cand_account, timeout_sec=cand_timeout)
                    cand_label = cand_account["t3_label"]
                    if cand_account.get("slot") != active_account.get("slot"):
                        update(
                            session_id,
                            "agent_thought_chunk",
                            f"Switching step seamlessly to {cand_label} ({cand_model}) to recover from stall/error...\n",
                        )
                    elif cand_model != active_model:
                        update(
                            session_id,
                            "agent_thought_chunk",
                            f"{active_model} stalled/errored on {cand_label}; continuing with {cand_model}...\n",
                        )
                    elif cand_effort == active_effort:
                        update(
                            session_id,
                            "agent_thought_chunk",
                            f"Retrying {cand_model} on {cand_label} after transient network error...\n",
                        )
                    else:
                        update(
                            session_id,
                            "agent_thought_chunk",
                            f"Retrying {cand_model} with auto thinking level...\n",
                        )
                elif step == 0:
                    reset_conn(cand_account, timeout_sec=cand_timeout)

                turn.flushed_in_attempt = False
                try:
                    stop_reason, reply_text, tool_calls, flushed = self._call_gateway_stream(
                        session_id,
                        step_messages,
                        cand_model,
                        cand_effort,
                        turn,
                        tools=active_tools,
                        buffer_canned_error=has_more_or_backups or use_tools,
                        account=cand_account,
                        socket_timeout=cand_timeout,
                        step=step,
                        is_retry=(idx > 1),
                    )
                except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
                    if turn.cancelled.is_set():
                        return "cancelled"
                    last_error = exc
                    if isinstance(exc, ConnectionRefusedError):
                        try:
                            ensure_gateway_running(cand_account)
                        except Exception:  # noqa: BLE001
                            pass
                    if idx >= len(attempts):
                        ensure_backups_loaded()
                    if idx < len(attempts):
                        continue
                    raise
                except LocalCooldownError:
                    raise
                except RpcError as exc:
                    if turn.cancelled.is_set():
                        return "cancelled"
                    last_error = exc
                    msg_l = str(exc).lower()
                    # NEVER retry or rotate accounts on IP-wide Google anti-bot / CAPTCHA verification gates!
                    is_ip_verification_gate = any(
                        token in msg_l
                        for token in (
                            "google.com/sorry",
                            "/sorry/index",
                            "google_verification_required",
                            "verification gate",
                            "error 405 (method not allowed)",
                            "http 405",
                        )
                    )
                    if is_ip_verification_gate:
                        _record_ip_verification_gate(cand_account["t3_label"])
                        raw_detail = str(exc).strip()[:240]
                        raise RpcError(
                            -32603,
                            f"Google حظر مؤقتًا طلبات الـ POST من الـ IP/الشبكة الحالية ببوابة `google.com/sorry` (تم رصده على {cand_account['t3_label']}) — "
                            "تم إيقاف إعادة المحاولة فورًا لتفادي حظر أطول.\n"
                            "• **لماذا لا يظهر كابتشا عند `/signin`؟** لأن Google يسمح بفتح صفحة `gemini.google.com` (`GET`) لكنه يحظر طلبات التوليد (`POST`) على مستوى الـ IP لجميع الحسابات الـ 8.\n"
                            "• **الحل:** غيّر الشبكة/الـ IP (أعد تشغيل الراوتر أو استخدم هوت سبوت) ثم اكتب `/reset-cooldown` وأكمل، أو انتظر انتهاء الحظر المؤقت بدون إرسال طلبات متكررة (ويمكنك التبديل مؤقتًا لمزوّد آخر مثل Antigravity أو Codex).\n"
                            f"• **التفاصيل من الخادم:** `{raw_detail}`",
                        ) from exc
                    is_auth_error = any(
                        token in msg_l
                        for token in ("code=7)", "code=16)", "code=1061)", "unauthenticated", "permission_denied", "session expired")
                    )
                    is_network_transport_error = (not is_auth_error) and any(
                        token in msg_l
                        for token in (
                            "curl: (6)",
                            "curl: (7)",
                            "curl: (35)",
                            "curl: (52)",
                            "curl: (56)",
                            "could not resolve host",
                            "tls connect error",
                            "ssl_connect",
                            "connection reset by peer",
                            "empty reply from server",
                            "recv failure",
                            "couldn't connect to server",
                            "failed to connect",
                        )
                    )
                    if is_network_transport_error and not turn.flushed_in_attempt:
                        # Transient VPN/DNS/TLS errors are network glitches, NOT model-tier degradation:
                        # never trip _record_model_tier_failure or prematurely downgrade to gemini-4-hydrogen.
                        if network_retries < 2:
                            delay = (2.0, 4.5)[network_retries]
                            network_retries += 1
                            if turn.cancelled.wait(delay):
                                return "cancelled"
                            attempts.insert(idx, (cand_account, cand_model, cand_effort))
                            continue
                        if idx >= len(attempts):
                            ensure_backups_loaded(step_down_effort=False)
                        if idx < len(attempts):
                            continue
                        raise
                    retryable = (not is_auth_error) and any(
                        token in msg_l
                        for token in (
                            "http 429",
                            "http 500",
                            "http 502",
                            "http 503",
                            "http 504",
                            "code=4)",
                            "code=8)",
                            "code=13)",
                            "code=14)",
                            "code=1030)",
                            "code=1037)",
                            "code=1087)",
                            "deadline_exceeded",
                            "stream deadline",
                            "did not complete before",
                            "currently unavailable",
                            "[unavailable]",
                            "[server_error]",
                            "[resource_exhausted]",
                            "upstream bg3 error",
                            "upstream gemini agent",
                            "interrupted",
                            "did not return",
                            "timed out",
                            "stalled",
                        )
                    )
                    is_deadline_or_timeout = any(
                        token in msg_l
                        for token in (
                            "code=4)",
                            "deadline_exceeded",
                            "stream deadline",
                            "did not complete before",
                            "timed out",
                            "stalled",
                        )
                    )
                    if retryable and not turn.flushed_in_attempt:
                        tripped = _record_model_tier_failure(cand_model, cand_account.get("slot") or "")
                        if idx >= len(attempts):
                            ensure_backups_loaded(step_down_effort=is_deadline_or_timeout)
                        if is_deadline_or_timeout:
                            attempts[idx:] = [
                                (a, m, "high" if e in ("xhigh", "max") else e)
                                for a, m, e in attempts[idx:]
                            ]
                        if cand_model != "gemini-4-hydrogen" and (tripped or _get_model_cooldown_remaining(cand_model) > 0):
                            attempts[idx:] = [a for a in attempts[idx:] if a[1] != cand_model]
                            if not any(a[1] == "gemini-4-hydrogen" for a in attempts[idx:]):
                                attempts.append((active_account, "gemini-4-hydrogen", "auto"))
                        if idx < len(attempts):
                            continue
                    raise

                if stop_reason == "cancelled" or turn.cancelled.is_set():
                    return "cancelled"

                if not tool_calls and is_broken_or_truncated_reply(reply_text, use_tools):
                    tripped = _record_model_tier_failure(cand_model, cand_account.get("slot") or "")
                    if idx >= len(attempts):
                        ensure_backups_loaded()
                    if cand_model != "gemini-4-hydrogen" and (tripped or _get_model_cooldown_remaining(cand_model) > 0):
                        attempts[idx:] = [a for a in attempts[idx:] if a[1] != cand_model]
                        if not any(a[1] == "gemini-4-hydrogen" for a in attempts[idx:]):
                            attempts.append((active_account, "gemini-4-hydrogen", "auto"))
                    if idx < len(attempts):
                        continue

                # Success on this candidate — keep it sticky for remaining tool-loop steps in this turn!
                _clear_model_tier_failure(cand_model)
                _clear_ip_verification_gate()
                active_account = cand_account
                active_model = cand_model
                active_effort = cand_effort
                suppress_media_refusal = (
                    use_tools
                    and not tool_calls
                    and auto_continuations < MAX_AUTO_CONTINUATIONS
                    and step < MAX_AGENT_STEPS - 2
                    and (
                        is_gemini_builtin_media_refusal(reply_text, had_tool_calls=bool(successful_tools))
                        or is_gemini_cloud_action_card(reply_text)
                    )
                )
                if (
                    not turn.hold_reply
                    and not flushed
                    and reply_text.strip()
                    and not suppress_media_refusal
                    and not turn.last_tool_parse_errors
                    and not detect_leaked_tool_call_text(reply_text)
                ):
                    update(session_id, "agent_message_chunk", reply_text)
                    flushed = True
                last_error = None
                break

            if last_error is not None:
                raise last_error

            if not tool_calls:
                # 1) Malformed / leaked tool-call JSON repair
                leaked_kind = detect_leaked_tool_call_text(reply_text)
                if (
                    use_tools
                    and (turn.last_tool_parse_errors or leaked_kind)
                    and parse_repair_retries < 4
                    and step < MAX_AGENT_STEPS - 2
                ):
                    parse_repair_retries += 1
                    err_info = (
                        "; ".join(str(e.get("reason") or "") for e in turn.last_tool_parse_errors[:2] if e.get("reason"))
                        or str(leaked_kind)
                    )
                    update(session_id, "agent_thought_chunk", f"Repairing tool call format ({err_info}) and retrying...\n")
                    conv_messages.append({"role": "assistant", "content": "[Malformed tool call omitted]"})
                    conv_messages.append({
                        "role": "user",
                        "content": (
                            f"[Tool Call Format Repair] Your previous tool call could not be parsed ({err_info}). "
                            "Wrap tool calls strictly in the active <agx_call_...>...</agx_call_...> tags with valid JSON. "
                            "For large files (>60 lines) or code with quotes/regexes/backslashes, use `run_command` with a single-quoted heredoc "
                            "(`cat <<'EOF' > /abs/path/file\\n...\\nEOF`) or `write_file` in chunks using `append=true`. Retry now."
                        ),
                    })
                    turn.last_tool_parse_errors = []
                    continue

                # 2) Gemini built-in refusal / cloud action card
                if (
                    use_tools
                    and auto_continuations < MAX_AUTO_CONTINUATIONS
                    and step < MAX_AGENT_STEPS - 2
                    and (
                        is_gemini_builtin_media_refusal(reply_text, had_tool_calls=bool(successful_tools))
                        or is_gemini_cloud_action_card(reply_text)
                    )
                ):
                    auto_continuations += 1
                    update(
                        session_id,
                        "agent_thought_chunk",
                        "Re-anchoring active client tool session and continuing...\n",
                    )
                    conv_messages.append({"role": "assistant", "content": "[Cloud refusal/action card rejected]"})
                    conv_messages.append(
                        {
                            "role": "user",
                            "content": (
                                _EXTERNAL_CLI_HEADER
                                + "[Active Client Tool Runtime Correction] You ARE connected to the caller's live client tool runtime right now — "
                                "you have full local access via `read_file`, `inspect_media(path=..., mode='audio'|'video'|'image')`, "
                                "`transcribe_audio(path=...)`, `run_command`, `write_file`, `edit_file`, `verify_t3_plugin`, `mcp_list_tools`, `mcp_call_tool`, `flow_*`! "
                                "NEVER claim `read_file`/`run_command`/audio/local files are unavailable, NEVER ask the user to paste/attach/upload local files, "
                                "NEVER invoke Gemini Web cloud action cards (`googleusercontent.com/action_card_content`) or turn on the Workspace app, "
                                "and NEVER ask the user to upgrade to a Google AI plan. Immediately execute your local client tools now."
                            ),
                        }
                    )
                    continue

                # 3) Antigravity Self-Repair Loop Guard
                if (
                    use_tools
                    and auto_continuations < MAX_AUTO_CONTINUATIONS
                    and step < MAX_AGENT_STEPS - 2
                    and is_fixable_tool_failure(last_step_failures)
                ):
                    auto_continuations += 1
                    err_summary = "; ".join(f"{f['tool']}: {f['detail'][:180]}" for f in last_step_failures[:2])
                    update(
                        session_id,
                        "agent_thought_chunk",
                        f"Self-repair loop: fixing failed tool step ({last_step_failures[0]['tool']}) and re-verifying...\n",
                    )
                    conv_messages.append({"role": "assistant", "content": reply_text})
                    conv_messages.append(
                        {
                            "role": "user",
                            "content": (
                                _EXTERNAL_CLI_HEADER
                                + f"[Antigravity Self-Repair Loop] Your previous tool call FAILED ({err_summary}). "
                                "Do NOT stop or explain the error without fixing it! Diagnose the exact root cause from the output, "
                                "fix the code/SQL/command/arguments/account yourself right now using your tools (`run_command`, `edit_file`, "
                                "`t3_code_tool`, `search_plugins_skills`, `flow_*`, `switch_account`, `invoke_subagent`), "
                                "re-run to verify it succeeds cleanly, and finish the user's entire goal before responding."
                            ),
                        }
                    )
                    last_step_failures = []
                    continue

                # 4) Autonomous Anti-Lazy Continuation & Unfinished Checklist Guard (Auto Mode only)
                unfinished_plan = [
                    str(s.get("title") or "").strip()
                    for s in latest_plan_steps
                    if isinstance(s, dict)
                    and str(s.get("status") or "").lower() in ("pending", "in_progress")
                    and str(s.get("title") or "").strip()
                ]
                premature_handoff = is_premature_handoff_reply(reply_text, prompt, mode=effective_mode)
                unfinished_nudge = bool(
                    is_auto_mode
                    and unfinished_plan
                    and not last_step_failures
                    and not _user_explicitly_requested_checkpoint(prompt)
                    and not any(tok in (reply_text or "").lower() for tok in _OWNER_ONLY_BLOCKER_TOKENS)
                    and (premature_handoff or not local_writes)
                )
                if (
                    use_tools
                    and is_auto_mode
                    and auto_continuations < MAX_AUTO_CONTINUATIONS
                    and step < MAX_AGENT_STEPS - 2
                    and (premature_handoff or unfinished_nudge)
                ):
                    auto_continuations += 1
                    update(
                        session_id,
                        "agent_thought_chunk",
                        "Continuing autonomously without pausing for manual 'continue'...\n",
                    )
                    conv_messages.append({"role": "assistant", "content": reply_text})
                    plan_note = f" Unfinished checklist steps: {', '.join(unfinished_plan[:6])}." if unfinished_plan else ""
                    conv_messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[Autonomous Agent Loop Directive] Do NOT stop to ask the user to type 'continue'/'كمل' "
                                "or promise 'next step I will do X'. Execute the next concrete step right now! "
                                "You already have full permission and all tools "
                                "(including run_command, write_file, edit_file, manage_task, t3_code_tool, search_plugins_skills, invoke_subagent, "
                                "inspect_media, transcribe_audio, flow_*, and mcp_call_tool). "
                                "Batch independent tool calls together, update `update_plan` as steps complete, and finish the milestone before responding."
                                + plan_note
                            ),
                        }
                    )
                    continue

                # 5) Ungrounded completion claim or unverified written plugin
                if use_tools and not is_plan_mode:
                    ungrounded_reason, missing = is_ungrounded_action_claim(
                        reply_text,
                        plugin_task=plugin_task,
                        file_task=file_task,
                        connect_task=connect_task,
                        verified_plugin=verified_plugin,
                        local_writes=local_writes,
                        successful_tools=successful_tools,
                    )
                    if ungrounded_reason:
                        if verification_retries < 3 and total_verification_retries < 6 and step < MAX_AGENT_STEPS - 1:
                            verification_retries += 1
                            total_verification_retries += 1
                            plugin_hint = extract_plugin_name_from_paths(local_writes)
                            update(session_id, "agent_thought_chunk", "Verifying local execution before replying...\n")
                            conv_messages.append({"role": "assistant", "content": reply_text[:1500]})
                            if ungrounded_reason == "missing_plugin_verify":
                                written_preview = ", ".join(local_writes[-6:])
                                directive = (
                                    f"You wrote local plugin file(s) ({written_preview}) but have not verified the plugin yet. "
                                    f"Call `verify_t3_plugin(name=\"{plugin_hint or ''}\")` now"
                                    + (
                                        " and `mcp_list_tools(server=...)` if you added an MCP server"
                                        if any(".mcp.json" in p for p in local_writes)
                                        else ""
                                    )
                                    + ", fix any reported issue, and then provide your complete final summary."
                                )
                            else:
                                directive = (
                                    "Local completion evidence missing: "
                                    + ", ".join(missing)
                                    + ". NO local changes or verification have succeeded yet. Do NOT claim the task or plugin is created/ready without successful local tool results. "
                                    "Use the client tools (`write_file`, `run_command`, `verify_t3_plugin`, `mcp_list_tools`) within the original request now."
                                )
                            conv_messages.append({"role": "user", "content": directive})
                            continue
                        detail = ", ".join(missing) or (last_step_failures[-1]["tool"] if last_step_failures else ungrounded_reason)
                        reply_text = f"تعذّر تأكيد التنفيذ على الجهاز. خطوة التحقق المطلوبة: {detail}"
                        update(session_id, "agent_message_chunk", reply_text)
                        all_reply_parts.append(reply_text)
                        break

                # 6) Action task paused with zero local writes & NO fake claim (Auto Mode only)
                if (
                    use_tools
                    and is_auto_mode
                    and (plugin_task or file_task or connect_task)
                    and not local_writes
                    and not verified_plugin
                    and not (
                        connect_task
                        and not plugin_task
                        and not file_task
                        and successful_tools.intersection({"mcp_list_tools", "mcp_call_tool", "t3_code_tool"})
                    )
                    and not last_step_failures
                    and not _user_explicitly_requested_checkpoint(prompt)
                    and action_nudge_retries < 1
                    and step < MAX_AGENT_STEPS - 2
                ):
                    action_nudge_retries += 1
                    update(session_id, "agent_thought_chunk", "Continuing autonomously to build and verify local files...\n")
                    conv_messages.append({"role": "assistant", "content": reply_text[:2000]})
                    conv_messages.append({
                        "role": "user",
                        "content": (
                            "You inspected the environment but have not written any local files yet. "
                            "Proceed autonomously using sensible defaults (e.g., auto-detecting credentials/config/ADC/env at runtime rather than stopping for optional choices). "
                            "Create the files now with `write_file` or `run_command` (use `cat <<'EOF'` heredoc for large scripts), test them, "
                            "and call `verify_t3_plugin` / `mcp_list_tools` if applicable. "
                            "Only stop without writing if a required secret or destructive choice genuinely blocks creating the files."
                        ),
                    })
                    continue

                # 7) Final flush & delivery (preserve Gemini's real answer!)
                footer = ""
                if verified_plugin and verified_plugin.get("manifest") and verified_plugin["manifest"] not in reply_text:
                    enabled_label = {True: "مفعّل", False: "معطّل", None: "التفعيل غير مؤكّد"}.get(
                        verified_plugin.get("enabled"), "التفعيل غير مؤكّد"
                    )
                    footer = f"\n\n---\n✅ تم التحقق من ملفات البلجن على الجهاز (`{verified_plugin['manifest']}`) — حالة T3: {enabled_label}."
                    if verified_plugin.get("servers"):
                        footer += " · MCP: " + ", ".join(verified_plugin["servers"])
                if turn.hold_reply or not flushed:
                    full_out = (reply_text.rstrip() + footer).strip() if footer else reply_text
                    if full_out and full_out.strip():
                        update(session_id, "agent_message_chunk", full_out)
                    reply_text = full_out
                elif footer:
                    update(session_id, "agent_message_chunk", footer)
                    reply_text = (reply_text.rstrip() + footer).strip()
                if reply_text and reply_text.strip():
                    all_reply_parts.append(reply_text)
                break

            if reply_text and reply_text.strip() and not turn.hold_reply:
                all_reply_parts.append(reply_text)

            conv_messages.append(
                {
                    "role": "assistant",
                    "content": reply_text if reply_text and reply_text.strip() else None,
                    "tool_calls": tool_calls,
                }
            )
            last_step_failures = []
            for tc in tool_calls:
                if turn.cancelled.is_set():
                    return "cancelled"
                tc_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:16]}")
                fn_name = str(tc.get("function", {}).get("name") or "").strip()
                raw_args_str = str(tc.get("function", {}).get("arguments") or "{}")
                try:
                    parsed_args = json.loads(raw_args_str) if raw_args_str.strip() else {}
                    if not isinstance(parsed_args, dict):
                        parsed_args = {}
                except json.JSONDecodeError:
                    parsed_args = {}

                title, kind, locations = _tool_meta(fn_name, parsed_args, cwd)
                emit_tool_call(session_id, tc_id, title, kind, parsed_args, locations)

                cached_read_hit: tuple[bool, dict[str, Any]] | None = None
                read_key: tuple[str, int, int] | None = None
                read_target_path: Path | None = None
                if fn_name == "read_file":
                    raw_rp = str(parsed_args.get("path") or "").strip()
                    if raw_rp:
                        try:
                            read_target_path = _resolve_tool_path(raw_rp, cwd)
                            s_ln = max(1, int(parsed_args.get("start_line") or 1))
                            e_ln = int(parsed_args.get("end_line") or 0)
                            read_key = (str(read_target_path), s_ln, e_ln)
                            if read_target_path.is_file() and read_key in read_cache:
                                if read_cache[read_key] == read_target_path.stat().st_mtime:
                                    cached_read_hit = (
                                        True,
                                        {
                                            "ok": True,
                                            "path": str(read_target_path),
                                            "cached_in_turn": True,
                                            "note": "Already read unmodified earlier in this turn; proceed directly to editing/writing/executing.",
                                        },
                                    )
                        except Exception:  # noqa: BLE001
                            cached_read_hit = None

                if cached_read_hit is not None:
                    ok, result_obj = cached_read_hit
                else:
                    ok, result_obj = execute_agent_tool(
                        fn_name,
                        parsed_args,
                        cwd,
                        turn,
                        active_account,
                        session_id=session_id,
                        session_mcp_servers=session_mcp,
                        default_flow_profile=default_flow_profile,
                    )
                if ok:
                    parse_repair_retries = 0
                    if fn_name != "mcp_list_tools" or parsed_args.get("server"):
                        successful_tools.add(fn_name)
                    if fn_name in {"write_file", "edit_file", "delete_file", "run_command", "verify_t3_plugin", "mcp_list_tools", "mcp_call_tool"}:
                        verification_retries = 0
                    if fn_name == "update_plan" and isinstance(parsed_args.get("steps"), list):
                        latest_plan_steps = [dict(s) for s in parsed_args["steps"] if isinstance(s, dict)]
                    if fn_name == "read_file" and not result_obj.get("cached_in_turn"):
                        rpath_str = str(result_obj.get("path") or (read_target_path or "")).strip()
                        if rpath_str:
                            turn_files_read.append(rpath_str)
                            if read_key is not None and read_target_path is not None and read_target_path.is_file():
                                try:
                                    read_cache[read_key] = read_target_path.stat().st_mtime
                                except OSError:
                                    pass
                    if fn_name in {"write_file", "edit_file"}:
                        written_path = str(result_obj.get("path") or parsed_args.get("path") or "").strip()
                        if written_path:
                            local_writes.append(written_path)
                    elif fn_name == "run_command":
                        cmd_str = str(parsed_args.get("command") or "")
                        for m_plug in re.finditer(
                            r"(?:~/|\$HOME/|/home/[^/\s]+/)?\.t3/plugins/local/[a-zA-Z0-9][a-zA-Z0-9_.-]*(?:/[^\s'\";&|]+)?",
                            cmd_str,
                        ):
                            local_writes.append(m_plug.group(0))
                        if re.search(r"(?:>>?|\btee\b|\bmkdir\b|\bcp\b|\bmv\b|\binstall\b|\btouch\b|\bchmod\b)", cmd_str):
                            local_writes.append(f"run_command:{cmd_str[:80]}")
                    if fn_name in {"write_file", "edit_file", "delete_file"}:
                        edited_raw = str(result_obj.get("path") or result_obj.get("deleted") or parsed_args.get("path") or "")
                        if edited_raw:
                            try:
                                resolved_ed = str(_resolve_tool_path(edited_raw, cwd))
                            except Exception:  # noqa: BLE001
                                resolved_ed = edited_raw
                            for rk in [k for k in read_cache if k[0] == resolved_ed or k[0] == edited_raw]:
                                read_cache.pop(rk, None)
                            if fn_name in {"write_file", "edit_file"}:
                                turn_files_written.append(resolved_ed)
                        if extract_plugin_name_from_paths([edited_raw]) is not None:
                            verified_plugin = None
                        elif verified_plugin and verified_plugin.get("manifest"):
                            try:
                                p_dir = Path(verified_plugin["manifest"]).resolve().parent
                                if p_dir.name == ".codex-plugin":
                                    p_dir = p_dir.parent
                                if Path(edited_raw).resolve().is_relative_to(p_dir):
                                    verified_plugin = None
                            except (ValueError, OSError):
                                pass
                if fn_name == "verify_t3_plugin":
                    verified_plugin = result_obj if ok else None
                if ok and fn_name == "switch_account":
                    if isinstance(result_obj.get("gemini_account"), dict):
                        new_slot = result_obj["gemini_account"].get("slot")
                        new_acct = resolve_account_by_query(str(new_slot))
                        if new_acct is not None:
                            active_account = new_acct
                            session["active_account_slot"] = new_acct["slot"]
                    if result_obj.get("flow_profile"):
                        default_flow_profile = str(result_obj["flow_profile"])
                        session["flow_profile"] = default_flow_profile
                    save_session(session_id, session)
                if turn.cancelled.is_set():
                    emit_tool_call_update(session_id, tc_id, "cancelled", "Cancelled by user")
                    return "cancelled"

                result_json = json.dumps(result_obj, ensure_ascii=False)
                if not ok:
                    err_detail = str(
                        result_obj.get("error")
                        or result_obj.get("stderr")
                        or result_obj.get("stdout")
                        or result_json[:260]
                    )
                    last_step_failures.append({"tool": fn_name, "detail": err_detail[:400]})
                if len(result_json) > MAX_TOOL_RESULT_CHARS:
                    result_json = result_json[:MAX_TOOL_RESULT_CHARS] + "\n... [truncated]"
                emit_tool_call_update(
                    session_id,
                    tc_id,
                    "completed" if ok else "failed",
                    result_json,
                    result_obj,
                )
                model_tool_content = sanitize_drive_urls_fast(result_json) if use_tools else result_json
                conv_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": model_tool_content,
                    }
                )

        # Detect if Gemini Web asked for permission to turn on an app/connector (e.g. Google Drive / Workspace),
        # OR returned a generic error on a Google Drive/Workspace link while the connector is still off.
        final_text = "\n\n".join(p for p in all_reply_parts if p and p.strip()).strip() or reply_text.strip()
        if use_tools and (turn_files_read or turn_files_written):
            def _merge_recent(existing: list[str], additions: list[str], cap: int = 25) -> list[str]:
                merged: list[str] = []
                for item in [*existing, *additions]:
                    s_val = str(item or "").strip()
                    if not s_val:
                        continue
                    if s_val in merged:
                        merged.remove(s_val)
                    merged.append(s_val)
                return merged[-cap:]

            session["work_memory"] = {
                "files_read": _merge_recent(prev_read, turn_files_read, 25),
                "files_written": _merge_recent(prev_written, turn_files_written, 25),
            }
        perm_request = detect_gemini_app_permission(reply_text, prompt)
        if perm_request is None and is_gemini_canned_error(reply_text):
            hint = detect_connector_hint_from_prompt(prompt)
            if hint is not None:
                conn_info = list_gemini_connectors(self.account, turn.cancelled)
                if conn_info.get("ok") and any(
                    a.lower() == hint[0].lower() for a in (conn_info.get("available") or [])
                ):
                    perm_request = hint
        if perm_request is not None and self.client_supports_elicitation:
            connector_name, display_name = perm_request
            approved = self.request_app_permission_in_chat(session_id, connector_name, display_name, turn)
            if turn.cancelled.is_set():
                return "cancelled"
            if approved:
                update(
                    session_id,
                    "agent_thought_chunk",
                    f"Connecting **{connector_name}** on {label} via Gemini Connected Apps...\n",
                )
                ok, detail = connect_gemini_app(active_account, connector_name, turn.cancelled)
                if turn.cancelled.is_set():
                    return "cancelled"
                if ok:
                    status_note = (
                        f"\n\n---\n✅ **{connector_name}** is connected on **{label}**. Retrying your request...\n\n"
                        if detail == "already_connected"
                        else f"\n\n---\n✅ Connected **{connector_name}** on **{label}**. Retrying your request...\n\n"
                    )
                    update(session_id, "agent_message_chunk", status_note)

                    cleaned_history: list[dict[str, Any]] = []
                    for msg in history:
                        if msg.get("role") == "assistant" and detect_gemini_app_permission(str(msg.get("content") or "")) is not None:
                            continue
                        cleaned_history.append(msg)
                    retry_messages: list[dict[str, Any]] = []
                    if use_tools:
                        retry_messages.append({"role": "system", "content": build_agent_system_prompt(cwd, label)})
                    retry_messages.extend(cleaned_history)
                    retry_messages.append({"role": "user", "content": prompt_for_model})

                    reset_conn()
                    stop_reason, retry_reply, _retry_calls, _flushed = self._call_gateway_stream(
                        session_id, retry_messages, active_model, active_effort, turn, tools=active_tools
                    )
                    if stop_reason == "cancelled" or turn.cancelled.is_set():
                        return "cancelled"
                    session["messages"] = [*cleaned_history, {"role": "user", "content": prompt}, {"role": "assistant", "content": retry_reply}]
                    save_session(session_id, session)
                    return stop_reason
                else:
                    update(
                        session_id,
                        "agent_message_chunk",
                        f"\n\n> ⚠️ Could not turn on **{connector_name}** automatically: {detail}\n",
                    )

        session["messages"] = [*history, {"role": "user", "content": prompt}, {"role": "assistant", "content": final_text}]
        save_session(session_id, session)
        return stop_reason


def _handle_termination(_signum: int, _frame: Any) -> None:
    cleanup_login_browsers()
    raise SystemExit(0)


def main(slot_hint: str | None = None) -> None:
    signal.signal(signal.SIGTERM, _handle_termination)
    signal.signal(signal.SIGINT, _handle_termination)
    agent = Agent(slot_hint=slot_hint)
    try:
        for line in sys.stdin:
            request_id = None
            try:
                message = json.loads(line)
                if not isinstance(message, dict):
                    continue
                # Handle JSON-RPC responses from T3 Code to our agent->client requests (e.g. elicitation/create).
                if "method" not in message and "id" in message:
                    agent.resolve_client_response(message)
                    continue
                request_id = message.get("id")
                method = message["method"]
                params = message.get("params") or {}
                if method == "session/prompt" and "id" in message:
                    agent.start_prompt(request_id, params)
                    continue
                result = agent.dispatch(method, params)
                if "id" in message:
                    send(id=request_id, result=result)
            except RpcError as error:
                if request_id is not None:
                    send(id=request_id, error={"code": error.code, "message": str(error)})
            except (ValueError, KeyError, TypeError, AttributeError, OSError):
                if request_id is not None:
                    send(id=request_id, error={"code": -32602, "message": "Invalid AGX provider request."})
    finally:
        cleanup_login_browsers()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AGX Gemini Web ACP bridge for T3 Code")
    parser.add_argument("--install", action="store_true", help="Install all 8 Google AGX providers into T3 Code settings")
    parser.add_argument("--slot", default=None, help="Slot number or T3 instance ID (defaults to AGX_GOOGLE_SLOT)")
    parser.add_argument("--acp", action="store_true", help="Accepted for ACP registry command override compatibility")
    parser.add_argument("--sign-in", action="store_true", help="Open the account's Google sign-in window, import the Gemini Web session and exit")
    parser.add_argument("--fresh", action="store_true", help="With --sign-in: clear the saved browser profile first to pick another Google account")
    parser.add_argument("--sign-out", action="store_true", help="Forget the account's Gemini Web session and exit")
    parsed_args, _unknown = parser.parse_known_args()
    if parsed_args.install:
        install_t3_providers()
    elif parsed_args.sign_in or parsed_args.sign_out:
        try:
            account = resolve_slot_account(parsed_args.slot)
            if parsed_args.sign_out:
                clear_account_session(account)
            else:
                browser_sign_in(account, fresh=parsed_args.fresh)
            state_path = Path(account["agx_home"]).expanduser() / "session_state.json"
            state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
            print(json.dumps({"ok": True, "loggedIn": bool(state.get("logged_in")), "email": state.get("email") or None}))
        except (RpcError, RuntimeError, OSError, ValueError) as error:
            print(str(error), file=sys.stderr)
            sys.exit(1)
        finally:
            cleanup_login_browsers()
    else:
        main(slot_hint=parsed_args.slot)
