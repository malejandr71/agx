#!/usr/bin/env python3
"""Proactive background session refresher for AGX Google Gemini Web accounts.

Periodically refreshes normal Google session cookies/tokens from each slot's
saved Brave profile before they go stale (skips slots refreshed recently, spaces
requests politely, and aborts immediately if Google requests interactive sign-in
or human verification — never solving or bypassing CAPTCHAs).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import agx_acp  # noqa: E402

T3_SETTINGS_PATH = Path.home() / ".t3" / "userdata" / "settings.json"


def _load_enabled_google_instance_ids() -> set[str] | None:
    """Return enabled googleGemini instance IDs from T3 Code settings, or None if unavailable."""
    if not T3_SETTINGS_PATH.is_file():
        return None
    try:
        raw = json.loads(T3_SETTINGS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None
    instances = raw.get("providerInstances")
    if not isinstance(instances, dict):
        return None
    enabled_ids: set[str] = set()
    saw_google = False
    for inst_id, cfg in instances.items():
        if not isinstance(cfg, dict):
            continue
        if cfg.get("kind") != "googleGemini" and not str(inst_id).startswith("google_"):
            continue
        if cfg.get("kind") == "googleFlow" or str(inst_id).startswith("google_flow"):
            continue
        saw_google = True
        if cfg.get("enabled") is True:
            enabled_ids.add(str(inst_id))
    return enabled_ids if saw_google else None


def _cookie_age_hours(agx_home: Path) -> float:
    cookie_file = agx_home / "cookie.txt"
    if not cookie_file.is_file():
        return 9999.0
    return max(0.0, (time.time() - cookie_file.stat().st_mtime) / 3600.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Proactively refresh AGX Google session cookies before expiry.")
    parser.add_argument("--min-age-hours", type=float, default=5.0, help="Skip slots refreshed more recently than this (default 5.0h).")
    parser.add_argument("--spacing-sec", type=float, default=20.0, help="Polite pause between slots (default 20s).")
    parser.add_argument("--slot", type=int, default=None, help="Optional single slot number (1..8).")
    parser.add_argument("--all", action="store_true", help="Include disabled slots from accounts.json as well as enabled ones.")
    parser.add_argument("--dry-run", action="store_true", help="Only report which slots would be refreshed.")
    args = parser.parse_args()

    accounts = sorted(agx_acp.load_accounts(), key=lambda a: int(a.get("slot") or 0))
    if args.slot is not None:
        accounts = [a for a in accounts if int(a.get("slot") or -1) == args.slot]
    elif not args.all:
        enabled_ids = _load_enabled_google_instance_ids()
        if enabled_ids is not None:
            accounts = [a for a in accounts if str(a.get("t3_instance_id") or "") in enabled_ids]

    refreshed = 0
    skipped = 0
    needs_interactive = 0
    aborted = 0
    processed = 0

    for acct in accounts:
        slot = acct.get("slot")
        label = acct.get("t3_label") or f"slot {slot}"
        agx_home = Path(str(acct["agx_home"])).expanduser()
        age_h = _cookie_age_hours(agx_home)

        if age_h < args.min_age_hours:
            print(f"[skip] slot {slot} ({label}): cookie age {age_h:.2f}h < {args.min_age_hours}h")
            skipped += 1
            continue

        if args.dry_run:
            print(f"[would-refresh] slot {slot} ({label}): cookie age {age_h:.2f}h")
            continue

        if processed > 0 and args.spacing_sec > 0:
            time.sleep(args.spacing_sec)
        processed += 1

        slot_key = str(acct.get("t3_instance_id") or slot or agx_home)
        agx_acp._LAST_SILENT_REFRESH.pop(slot_key, None)
        ok = agx_acp.try_silent_cookie_refresh(acct)
        if ok:
            print(f"[ok] slot {slot} ({label}): refreshed session cookies & tokens.")
            refreshed += 1
        else:
            reason = agx_acp._LAST_SILENT_REFRESH_REASON.get(slot_key, "")
            if reason == "sorry":
                print(
                    f"[abort-sorry] slot {slot} ({label}): Google IP anti-bot verification gate (google.com/sorry) detected; "
                    "aborting remaining slots immediately."
                )
                needs_interactive += 1
                aborted = 1
                break
            if reason == "dns":
                print(
                    f"[abort-dns] slot {slot} ({label}): DNS resolution failure while refreshing; "
                    "aborting remaining slots until network recovers."
                )
                aborted = 1
                break
            print(f"[needs-signin] slot {slot} ({label}): interactive sign-in or verification required in visible browser (/signin).")
            needs_interactive += 1

    print(f"Summary: refreshed={refreshed}, skipped={skipped}, needs_interactive={needs_interactive}, aborted={aborted}")


if __name__ == "__main__":
    main()
