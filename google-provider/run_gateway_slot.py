#!/usr/bin/env python3
"""Systemd runner for a single AGX Google Gemini Web local gateway slot (1..8)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ACCOUNTS_FILE = BASE_DIR / "accounts.json"
AGX_CLI = Path("/home/okaab/.local/opt/agx/src/agx_cli.py")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: run_gateway_slot.py <slot>")
    slot = int(sys.argv[1])
    raw = json.loads(ACCOUNTS_FILE.read_text(encoding="utf-8"))
    accounts = raw.get("accounts", []) if isinstance(raw, dict) else raw
    acct = next((a for a in accounts if isinstance(a, dict) and int(a.get("slot", -1)) == slot), None)
    if acct is None:
        raise SystemExit(f"Unknown AGX slot: {slot}")

    agx_home = Path(str(acct["agx_home"])).expanduser()
    agx_home.mkdir(parents=True, exist_ok=True)
    port = int(acct["gateway_port"])

    # Clear stale PID file if present from a non-systemd run
    pid_file = agx_home / "gateway.pid"
    if pid_file.exists():
        try:
            pid_file.unlink()
        except OSError:
            pass

    os.environ["AGX_HOME"] = str(agx_home)
    os.environ["PYTHONUNBUFFERED"] = "1"

    # Ensure gateway_config.json exists
    if not (agx_home / "gateway_config.json").is_file():
        import subprocess
        subprocess.run(
            [sys.executable, str(AGX_CLI), "gateway", "init", "--host", "127.0.0.1", "--port", str(port), "--feature-mode", "chat"],
            check=False,
        )

    os.execv(
        sys.executable,
        [
            sys.executable,
            str(AGX_CLI),
            "gateway",
            "start",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--project",
            "agx-local",
            "--location",
            "global",
            "--timeout",
            # Pro models can think for minutes before answering; the backend streams meanwhile.
            "900",
            "--feature-mode",
            "chat",
        ],
    )


if __name__ == "__main__":
    main()
