#!/usr/bin/env bash
# agx-google.sh — إدارة 8 حسابات Google (Gemini Web) عبر AGX_HOME معزولة + 8 بوابات
# الاستخدام:
#   ./google-provider/agx-google.sh status         # حالة الـ 8 حسابات
#   ./google-provider/agx-google.sh gateway-start  # تشغيل 8 بوابات 18080-18087
#   ./google-provider/agx-google.sh gateway-stop   # إيقاف البوابات
#   ./google-provider/agx-google.sh gateway-status # حالة البوابات
#   ./google-provider/agx-google.sh connect-t3      # إضافة مزوّد AGX مباشرة في T3
#   ./google-provider/agx-google.sh connect-opencode  # تجهيز بوابات وإعداد OpenCode الخاص بـ T3
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AGX_PY="$ROOT_DIR/src/agx_cli.py"
ACCOUNTS_FILE="$ROOT_DIR/google-provider/accounts.json"
TEMPLATE_FILE="$ROOT_DIR/google-provider/accounts.template.json"

if [ ! -f "$ACCOUNTS_FILE" ]; then
  echo "accounts.json غير موجود — أنسخ القالب واملأ الإيميلات الثمانية:"
  echo "  cp $TEMPLATE_FILE $ACCOUNTS_FILE"
  echo "  ثم عدّل حقل email لكل slot."
  exit 1
fi

slot_field() {
  local slot="$1" field="$2"
  python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); print(next(a[sys.argv[3]] for a in d["accounts"] if a["slot"] == int(sys.argv[2])))' "$ACCOUNTS_FILE" "$slot" "$field"
}

all_slots() {
  python3 -c 'import json, sys; print(" ".join(str(a["slot"]) for a in json.load(open(sys.argv[1]))["accounts"]))' "$ACCOUNTS_FILE"
}

expand_home() {
  local p="$1"
  if [[ "$p" == "~"* ]]; then echo "$HOME${p:1}"; else echo "$p"; fi
}

run_agx() {
  local slot="$1"; shift
  local home_raw; home_raw="$(slot_field "$slot" agx_home)"
  local home_dir; home_dir="$(expand_home "$home_raw")"
  mkdir -p "$home_dir"; chmod 700 "$home_dir"
  AGX_HOME="$home_dir" python3 "$AGX_PY" "$@"
}

cmd="${1:-help}"
case "$cmd" in
  status)
    for s in $(all_slots); do
      label="$(slot_field "$s" t3_label)"
      echo "=== [$s] $label ==="
      run_agx "$s" status 2>&1 | head -n 20 || true
    done
    ;;
  models)
    s="${2:-1}"
    run_agx "$s" models 2>&1 | head -n 60
    ;;
  gateway-start)
    slots="${2:-$(all_slots)}"
    for s in $slots; do
      port="$(slot_field "$s" gateway_port)"
      echo "--- starting gateway slot $s on 127.0.0.1:$port ---"
      run_agx "$s" gateway start --daemon --host 127.0.0.1 --port "$port" --feature-mode chat
    done
    ;;
  gateway-stop)
    for s in $(all_slots); do
      echo "--- stopping gateway slot $s ---"
      run_agx "$s" gateway stop 2>&1 | tail -n 3 || true
    done
    ;;
  gateway-status)
    for s in $(all_slots); do
      port="$(slot_field "$s" gateway_port)"
      echo "=== slot $s : 127.0.0.1:$port ==="
      run_agx "$s" gateway status 2>&1 | tail -n 8 || true
    done
    ;;
  connect-t3|connect-opencode)
    for s in $(all_slots); do
      port="$(slot_field "$s" gateway_port)"
      # gateway init prints its generated local API key, so suppress stdout.
      run_agx "$s" gateway init --host 127.0.0.1 --port "$port" --feature-mode chat >/dev/null
    done
    if [[ "$cmd" == connect-t3 ]]; then
      python3 "$ROOT_DIR/google-provider/agx_acp.py" --install
    else
      python3 "$ROOT_DIR/google-provider/merge_opencode_providers.py"
    fi
    ;;
  *)
    echo "usage: agx-google.sh {status|models [slot]|gateway-start [slot]|gateway-stop|gateway-status|connect-t3|connect-opencode}"
    exit 1
    ;;
esac
