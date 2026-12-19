#!/usr/bin/env bash
# Installs the gateway's Gemini Web backend (gemini_webapi, pinned) into webapi-venv and applies
# the AGX patch that passes Gemini Web's thinking level (Low=1, Medium=4, High=2) through.
# The gateway services run with this venv's python (see agx-gateway@.service).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/webapi-venv"
VERSION="${GEMINI_WEBAPI_VERSION:-2.1.1}"
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install -q "gemini_webapi==$VERSION"
CLIENT="$("$VENV/bin/python" -c 'import gemini_webapi.client as c; print(c.__file__)')"
if ! grep -q AGX_THINKING_LEVEL_PASSTHROUGH "$CLIENT"; then
  python3 - "$CLIENT" <<'PY'
import sys, pathlib
p = pathlib.Path(sys.argv[1]); s = p.read_text()
old = "2 if extended_thinking else 1"
new = "(extended_thinking if type(extended_thinking) is int else (2 if extended_thinking else 1))"
if s.count(old) != 2:
    sys.exit(f"unexpected gemini_webapi source: {s.count(old)} thinking-level sites")
s = s.replace(old, new) + "\n# AGX_THINKING_LEVEL_PASSTHROUGH: extended_thinking may be the level number (1, 4 or 2).\n"
p.write_text(s)
PY
fi
UNIT="$HOME/.config/systemd/user/agx-gateway@.service"
if [ -f "$UNIT" ] && ! grep -q "$VENV/bin/python" "$UNIT"; then
  sed -i "s#^ExecStart=[^ ]*python3* #ExecStart=$VENV/bin/python #" "$UNIT"
  systemctl --user daemon-reload || true
  echo "agx-gateway@.service now runs with $VENV/bin/python (restart the gateways to apply)"
fi
echo "gemini_webapi $VERSION ready in $VENV"
