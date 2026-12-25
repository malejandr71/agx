#!/usr/bin/env python3
"""Local account router for the AGX Google Gemini Web gateway slots.

Listens on 127.0.0.1:18090 and forwards each request to one signed-in slot gateway
(ports 18080-18087 and 18637), chosen by model tier, conversation affinity and slot health.

* Neon (MODE_CATEGORY_PRO) and Helium (MODE_CATEGORY_FAST) only go to signed-in slots whose
  catalog advertises that tier; Auto (MODE_CATEGORY_FLASH_LITE) goes to any signed-in slot.
* Two consecutive transport/silent/502/503/504 failures open a slot's circuit for 120 s;
  401 marks the slot as needing a new sign-in; 429 parks it for its Retry-After.
* A failure before any byte reached the client fails over at most once, to another eligible
  slot, with the full original body and without the first slot's conversation id. Once bytes
  have been sent downstream nothing is retried.
* No email address is ever read into logs, headers or the synced session state.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import http.client
import json
import logging
import os
import re
import secrets
import sys
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterable

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ACCOUNTS = BASE_DIR / "accounts.json"
DEFAULT_STATE_DIR = Path("~/.config/agx-google-router").expanduser()
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18090

TIER_PRO = "MODE_CATEGORY_PRO"  # Neon
TIER_FAST = "MODE_CATEGORY_FAST"  # Helium
TIER_FLASH = "MODE_CATEGORY_FLASH_LITE"  # Auto
RESTRICTED_TIERS = frozenset({TIER_PRO, TIER_FAST})
TIER_LABELS = {TIER_PRO: "Neon", TIER_FAST: "Helium", TIER_FLASH: "Auto"}

FAILURE_THRESHOLD = 2
CIRCUIT_OPEN_SECONDS = 120.0
DEFAULT_RATE_LIMIT_SECONDS = 60.0
MAX_RATE_LIMIT_SECONDS = 3600.0
RELOAD_SECONDS = 5.0
SYNC_INTERVAL_SECONDS = 30.0
QUOTA_REFRESH_SECONDS = 120.0
QUOTA_STALE_SECONDS = 300.0
UPSTREAM_CONNECT_SECONDS = 5.0
UPSTREAM_READ_SECONDS = float(os.environ.get("AGX_ROUTER_UPSTREAM_TIMEOUT", "480") or 480)
# Keep the whole Neon header wait inside the ACP client's 155-second header timeout.
NEON_RESPONSE_HEADER_SECONDS = 150.0
MAX_ATTEMPTS = int(os.environ.get("AGX_ROUTER_MAX_ATTEMPTS", "4") or 4)
FAILOVER_STATUSES = frozenset({401, 429, 502, 503, 504})
SINGLE_ATTEMPT_HEADER = "X-AGX-Router-Single-Attempt"
CONVERSATION_HEADER = "x-agx-conversation-id"
AFFINITY_LIMIT = 4096
CHUNK_BYTES = 65536

HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
    "trailers", "transfer-encoding", "upgrade",
})
REQUEST_SKIP = HOP_BY_HOP | {
    "host", "content-length", "x-goog-api-key", "authorization", "x-api-key", "api-key",
    SINGLE_ATTEMPT_HEADER.lower(), CONVERSATION_HEADER,
}
RESPONSE_SKIP = HOP_BY_HOP | {"server", "date"}
SLOT_CONFIG_FIELDS = ("project", "location", "api_version", "transport", "feature_mode", "default_effort")

LOG = logging.getLogger("agx-router")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_KEY_QUERY_RE = re.compile(r"(key=)[^&\s]+")
_MODEL_PATH_RE = re.compile(r"/models/([^/:?]+)")
_RETRY_DELAY_RE = re.compile(rb'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')


def redact(text: Any) -> str:
    """Text safe for logs: no email addresses, no ?key= values."""
    return _KEY_QUERY_RE.sub(r"\1<redacted>", _EMAIL_RE.sub("<email>", str(text)))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_private_json(path: Path, data: Any) -> bool:
    """Writes `data` atomically with mode 0600; returns False when the file already matched."""
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    try:
        if path.read_text(encoding="utf-8") == text:
            os.chmod(path, 0o600)
            return False
    except OSError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)
    os.chmod(path, 0o600)
    return True


def key_strings(keys: Any) -> list[str]:
    """API keys from a gateway_config.json `keys` list (plain strings or objects)."""
    out: list[str] = []
    for item in keys if isinstance(keys, list) else []:
        if isinstance(item, str) and item:
            out.append(item)
        elif isinstance(item, dict):
            for field in ("key", "value", "api_key", "secret", "token"):
                value = item.get(field)
                if isinstance(value, str) and value:
                    out.append(value)
                    break
    return out


def tier_for_name(model: str) -> str | None:
    """The Gemini Web tier a model name asks for, judged from the name alone."""
    name = (model or "").strip().lower()
    if not name:
        return None
    words = set(re.split(r"[^a-z0-9.]+", name))
    if "neon" in name or "pro" in words:
        return TIER_PRO
    if "hydrogen" in name or "helium" in name:
        return TIER_FAST
    if "flash" in name or "lite" in words or "auto" in words:
        return TIER_FLASH
    return None


def extract_model(path: str, body: Any) -> str:
    match = _MODEL_PATH_RE.search(urllib.parse.urlsplit(path).path)
    if match:
        return urllib.parse.unquote(match.group(1))
    if isinstance(body, dict) and isinstance(body.get("model"), str):
        return body["model"].rsplit("/", 1)[-1]
    return ""


def _texts(parts: Any) -> list[str]:
    if isinstance(parts, str):
        return [parts] if parts else []
    if not isinstance(parts, list):
        return []
    return [p["text"] for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)]


def first_user_text(body: Any) -> str:
    """The first user message of a Vertex, OpenAI or Anthropic style request body."""
    if not isinstance(body, dict):
        return ""
    contents = body.get("contents")
    for item in contents if isinstance(contents, list) else []:
        if isinstance(item, dict) and item.get("role", "user") == "user":
            texts = _texts(item.get("parts"))
            if texts:
                return "\n".join(texts)
    messages = body.get("messages")
    for msg in messages if isinstance(messages, list) else []:
        if isinstance(msg, dict) and msg.get("role") == "user":
            texts = _texts(msg.get("content"))
            if texts:
                return "\n".join(texts)
    if isinstance(body.get("input"), str):
        return body["input"]
    return ""


def affinity_key(body: Any) -> str:
    text = first_user_text(body)
    return "msg:" + hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:32] if text else ""


def _error_body(status: int, code: str, message: str) -> bytes:
    return json.dumps({"error": {"code": status, "status": code, "message": message}}).encode()


def _retry_after_seconds(headers: Iterable[tuple[str, str]], data: bytes) -> float:
    for key, value in headers:
        if key.lower() == "retry-after":
            try:
                return float(value)
            except ValueError:
                break
    match = _RETRY_DELAY_RE.search(data or b"")
    if match:
        return float(match.group(1))
    return DEFAULT_RATE_LIMIT_SECONDS


def _close(resp: Any) -> None:
    for obj in (resp, getattr(resp, "agx_conn", None)):
        if obj is None:
            continue
        try:
            obj.close()
        except Exception:  # noqa: BLE001
            pass


def _drain(resp: Any) -> bytes:
    try:
        return resp.read() or b""
    except (OSError, http.client.HTTPException):
        return b""
    finally:
        _close(resp)


def _read_chunk(resp: Any) -> bytes:
    read1 = getattr(resp, "read1", None)
    return read1(CHUNK_BYTES) if read1 is not None else resp.read(CHUNK_BYTES)


def open_upstream(
    slot: "Slot",
    method: str,
    path: str,
    headers: dict[str, str],
    body: bytes,
    *,
    response_timeout: float | None = None,
) -> Any:
    """Sends the request to a slot gateway and returns its http.client response."""
    started = time.monotonic()
    conn = http.client.HTTPConnection("127.0.0.1", slot.port, timeout=UPSTREAM_CONNECT_SECONDS)
    try:
        conn.connect()
        sock = conn.sock
        initial_timeout = (
            min(UPSTREAM_READ_SECONDS, response_timeout)
            if response_timeout is not None else UPSTREAM_READ_SECONDS
        )
        sock.settimeout(initial_timeout)
        send_body = body if body or method not in ("GET", "HEAD") else None
        conn.request(method, path, body=send_body, headers=headers)
        if response_timeout is not None:
            remaining = response_timeout - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError("Gemini Web response header deadline expired")
            sock.settimeout(min(UPSTREAM_READ_SECONDS, remaining))
        resp = conn.getresponse()
        if resp.status not in FAILOVER_STATUSES:
            sock.settimeout(UPSTREAM_READ_SECONDS)
    except BaseException:
        conn.close()
        raise
    resp.agx_conn = conn
    return resp


class Slot:
    """One gateway slot's routing state. Holds no email or other account identity."""

    def __init__(self, slot_id: int, port: int, home: Path) -> None:
        self.slot_id = slot_id
        self.port = port
        self.home = home
        self.api_key = ""
        self.logged_in = False
        self.models: list[dict[str, Any]] = []
        self.tiers: set[str] = set()
        self.session_mtime: float | None = None
        self._slot_failures = 0
        self.open_until = 0.0
        self.tier_failures: dict[str, int] = {}
        self.tier_open_until: dict[str, float] = {}
        self.tier_last_error: dict[str, str] = {}
        self.cooldown_until = 0.0
        self.reauth = False
        self.reauth_mtime: float | None = None
        self.last_error = ""
        self.inflight = 0
        self.last_used = 0.0
        self.pro_quota: tuple[float, int, float] | None = None

    @property
    def failures(self) -> int:
        return max([self._slot_failures, *self.tier_failures.values()])

    @failures.setter
    def failures(self, value: int) -> None:
        self._slot_failures = value
        if value == 0:
            self.tier_failures.clear()

    def pro_remaining(self, now: float) -> int | None:
        if self.pro_quota is None:
            return None
        checked_at, remaining, resets_at = self.pro_quota
        if now - checked_at >= QUOTA_STALE_SECONDS or (resets_at and time.time() >= resets_at):
            return None
        return remaining

    def healthy(self, now: float, tier: str | None = None) -> bool:
        if not (
            self.logged_in
            and bool(self.api_key)
            and not self.reauth
            and now >= self.open_until
            and now >= self.cooldown_until
        ):
            return False
        if tier and now < self.tier_open_until.get(tier, 0.0):
            return False
        return True

    def model_id_for(self, tier: str) -> str:
        for rec in self.models:
            if rec.get("mode_category") == tier and rec.get("id"):
                return str(rec["id"])
        return ""

    def public(self, now: float) -> dict[str, Any]:
        tier_circuits = {
            TIER_LABELS.get(t, t): round(max(0.0, until - now), 1)
            for t, until in self.tier_open_until.items()
            if until > now
        }
        return {
            "slot": self.slot_id,
            "port": self.port,
            "logged_in": self.logged_in,
            "tiers": sorted(TIER_LABELS.get(t, t) for t in self.tiers),
            "healthy": self.healthy(now),
            "consecutive_failures": self.failures,
            "circuit_open_seconds": round(max(0.0, self.open_until - now), 1),
            "tier_circuit_open_seconds": tier_circuits,
            "cooldown_seconds": round(max(0.0, self.cooldown_until - now), 1),
            "reauth_needed": self.reauth,
            "inflight": self.inflight,
            "last_error": self.last_error,
            "neon_quota_known": self.pro_remaining(now) is not None,
        }


class Downstream:
    """Where a routed response goes; `start` sends status and headers, `write` sends bytes."""

    def start(self, status: int, headers: list[tuple[str, str]]) -> None:  # pragma: no cover
        raise NotImplementedError

    def write(self, data: bytes) -> None:  # pragma: no cover
        raise NotImplementedError


class Router:
    def __init__(
        self,
        accounts_path: Path | str = DEFAULT_ACCOUNTS,
        state_dir: Path | str = DEFAULT_STATE_DIR,
        *,
        clock: Callable[[], float] = time.monotonic,
        allowed_slots: set[int] | None = None,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self.accounts_path = Path(accounts_path).expanduser()
        self.state_dir = Path(state_dir).expanduser()
        self.allowed_slots = allowed_slots
        self.clock = clock
        self.opener = opener or open_upstream
        self.lock = threading.RLock()
        self.slots: dict[int, Slot] = {}
        self.affinity: collections.OrderedDict[str, int] = collections.OrderedDict()
        self.conv_owner: collections.OrderedDict[str, int] = collections.OrderedDict()
        self.api_keys: list[str] = []
        self._loaded_at: float | None = None

    # ------------------------------------------------------------ configuration
    def _accounts(self) -> list[dict[str, Any]]:
        raw = _read_json(self.accounts_path)
        accounts = raw.get("accounts", []) if isinstance(raw, dict) else raw
        allowed = {str(n) for n in self.allowed_slots} if self.allowed_slots is not None else None
        return [
            a for a in accounts or []
            if isinstance(a, dict) and (allowed is None or str(a.get("slot")) in allowed)
        ]

    def _slot_config_template(self) -> dict[str, Any]:
        for acct in self._accounts():
            home = str(acct.get("agx_home") or "")
            if not home:
                continue
            cfg = _read_json(Path(home).expanduser() / "gateway_config.json")
            if isinstance(cfg, dict):
                return cfg
        return {}

    def ensure_config(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> Path:
        """Creates the router's own gateway_config.json (0600) and loads its API keys."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.state_dir, 0o700)
        path = self.state_dir / "gateway_config.json"
        cfg = _read_json(path)
        cfg = cfg if isinstance(cfg, dict) else {}
        keys = key_strings(cfg.get("keys"))
        if not keys:
            keys = ["agx-router-" + secrets.token_urlsafe(32)]
            cfg["keys"] = keys
        template = self._slot_config_template()
        for field in SLOT_CONFIG_FIELDS:
            if field not in cfg and field in template:
                cfg[field] = template[field]
        cfg["host"], cfg["port"] = host, int(port)
        cfg.setdefault("updated_at", _now_iso())
        _write_private_json(path, cfg)
        self.api_keys = keys
        return path

    def reload(self, force: bool = False) -> None:
        """Re-reads accounts.json and each slot's API key, sign-in state and model catalog."""
        now = self.clock()
        with self.lock:
            if not force and self._loaded_at is not None and now - self._loaded_at < RELOAD_SECONDS:
                return
            self._loaded_at = now
            # Other AGX tools may rotate the router's key on disk; a stale copy would 401 every client.
            own = _read_json(self.state_dir / "gateway_config.json")
            self.api_keys = (key_strings(own.get("keys")) if isinstance(own, dict) else []) or self.api_keys
            seen: set[int] = set()
            for acct in self._accounts():
                try:
                    slot_id = int(acct["slot"])
                    port = int(acct["gateway_port"])
                    home = Path(str(acct["agx_home"])).expanduser()
                except (KeyError, TypeError, ValueError):
                    continue
                slot = self.slots.get(slot_id)
                if slot is None:
                    slot = self.slots[slot_id] = Slot(slot_id, port, home)
                if slot.home != home:
                    slot.pro_quota = None
                slot.port, slot.home = port, home
                cfg = _read_json(home / "gateway_config.json")
                keys = key_strings(cfg.get("keys")) if isinstance(cfg, dict) else []
                slot.api_key = keys[0] if keys else ""
                state_path = home / "session_state.json"
                state = _read_json(state_path)
                state = state if isinstance(state, dict) else {}
                try:
                    mtime: float | None = state_path.stat().st_mtime
                except OSError:
                    mtime = None
                slot.logged_in = state.get("logged_in") is True
                records = state.get("available_models")
                slot.models = [
                    {k: rec[k] for k in ("id", "title", "description", "mode_category", "thinking_levels") if k in rec}
                    for rec in (records if isinstance(records, list) else [])
                    if isinstance(rec, dict) and rec.get("id")
                ]
                slot.tiers = {str(r["mode_category"]) for r in slot.models if r.get("mode_category")}
                if not slot.logged_in:
                    slot.pro_quota = None
                if slot.reauth and mtime != slot.reauth_mtime:
                    # A new sign-in rewrote session_state.json: give the slot another chance.
                    slot.reauth = False
                    slot.last_error = ""
                slot.session_mtime = mtime
                seen.add(slot_id)
            for slot_id in [sid for sid in self.slots if sid not in seen]:
                del self.slots[slot_id]
        self.sync_state()

    def refresh_neon_quota(self) -> None:
        now = self.clock()
        with self.lock:
            slots = [
                s for s in self.slots.values()
                if s.healthy(now) and TIER_PRO in s.tiers
                and (s.pro_quota is None or now - s.pro_quota[0] >= QUOTA_REFRESH_SECONDS)
            ]
        for slot in slots:
            home = slot.home
            try:
                resp = self.opener(slot, "GET", "/agx/usage", self.upstream_headers([], slot, ""), b"")
                status = resp.status
                data = _drain(resp)
                if status != 200:
                    continue
                payload = json.loads(data)
                buckets = payload.get("buckets", []) if isinstance(payload, dict) else []
                for bucket in buckets:
                    if not isinstance(bucket, dict) or bucket.get("actionId") != 4:
                        continue
                    remaining = bucket.get("remaining")
                    if not isinstance(remaining, int) or remaining < 0:
                        continue
                    reset = bucket.get("resetsAt")
                    resets_at = datetime.fromisoformat(reset).timestamp() if isinstance(reset, str) else 0
                    with self.lock:
                        if self.slots.get(slot.slot_id) is slot and slot.home == home:
                            slot.pro_quota = (self.clock(), remaining, resets_at)
                    break
            except (OSError, http.client.HTTPException, ValueError, OverflowError):
                LOG.debug("Quota refresh failed for slot %d", slot.slot_id)

    # ------------------------------------------------------------------ catalog
    def catalog(self) -> tuple[list[dict[str, Any]], int]:
        """Union of the signed-in slots' models (one entry per model) and the signed-in count."""
        with self.lock:
            signed = [s for s in sorted(self.slots.values(), key=lambda s: s.port) if s.logged_in]
            seen_ids: set[str] = set()
            seen_models: set[tuple[Any, str]] = set()
            union: list[dict[str, Any]] = []
            for slot in signed:
                for rec in slot.models:
                    ident = (rec.get("mode_category"), str(rec.get("title") or ""))
                    if rec["id"] in seen_ids or ident in seen_models:
                        continue
                    seen_ids.add(rec["id"])
                    seen_models.add(ident)
                    union.append(dict(rec))
        return union, len(signed)

    def sync_state(self) -> bool:
        """Writes the router's session_state.json (0600) when the union catalog changed."""
        union, signed = self.catalog()
        state = {
            "logged_in": signed > 0,
            "available_models": union,
            "router": {"signed_in_slots": signed, "slots": len(self.slots)},
        }
        path = self.state_dir / "session_state.json"
        current = _read_json(path)
        if isinstance(current, dict) and {k: v for k, v in current.items() if k != "synced_at"} == state:
            return False
        try:
            return _write_private_json(path, {**state, "synced_at": _now_iso()})
        except OSError as exc:
            LOG.warning("could not write router session state: %s", type(exc).__name__)
            return False

    def tier_for(self, model: str) -> str | None:
        if model:
            low = model.lower()
            with self.lock:
                for slot in self.slots.values():
                    for rec in slot.models:
                        if model == rec.get("id") or low == str(rec.get("title") or "").lower():
                            return rec.get("mode_category")
        return tier_for_name(model)

    def _slot_model_id(self, model: str, slot: Slot) -> str:
        """The target slot's id for the same model when `model` is another slot's opaque id."""
        if not model:
            return ""
        with self.lock:
            tier = None
            for other in self.slots.values():
                for rec in other.models:
                    if rec.get("id") == model:
                        tier = rec.get("mode_category")
                        break
                if tier:
                    break
            if not tier or any(rec.get("id") == model for rec in slot.models):
                return ""
            return slot.model_id_for(tier)

    # ------------------------------------------------------------------ routing
    def eligible(self, tier: str | None, now: float | None = None) -> list[Slot]:
        now = self.clock() if now is None else now
        with self.lock:
            slots = [s for s in sorted(self.slots.values(), key=lambda s: s.port) if s.healthy(now, tier)]
        if tier in RESTRICTED_TIERS:
            # Neon / Helium never go to an Auto-only account.
            slots = [s for s in slots if tier in s.tiers]
        if tier == TIER_PRO:
            slots = [s for s in slots if s.pro_remaining(now) != 0]
        return slots

    @staticmethod
    def _remember(table: collections.OrderedDict[str, int], key: str, slot_id: int) -> None:
        table[key] = slot_id
        table.move_to_end(key)
        while len(table) > AFFINITY_LIMIT:
            table.popitem(last=False)

    def choose(
        self, tier: str | None, conv_id: str = "", msg_key: str = "", exclude: Iterable[int] = ()
    ) -> Slot | None:
        now = self.clock()
        excluded = set(exclude)
        with self.lock:
            candidates = [s for s in self.eligible(tier, now) if s.slot_id not in excluded]
            if not candidates:
                return None
            preferred = self.conv_owner.get(conv_id) if conv_id else None
            if preferred is None and msg_key:
                preferred = self.affinity.get(msg_key)
            slot = next((s for s in candidates if s.slot_id == preferred), None)
            if slot is None:
                slot = min(
                    candidates,
                    key=lambda s: (
                        s.inflight,
                        -(s.pro_remaining(now) or 0) if tier == TIER_PRO else 0,
                        s.last_used,
                        s.port,
                    ),
                )
            slot.last_used = now
            if msg_key:
                self._remember(self.affinity, msg_key, slot.slot_id)
            return slot

    def record_success(self, slot: Slot, *, tier: str | None = None) -> None:
        with self.lock:
            slot._slot_failures = 0
            slot.open_until = 0.0
            slot.last_error = ""
            if tier:
                slot.tier_failures.pop(tier, None)
                slot.tier_open_until.pop(tier, None)
                slot.tier_last_error.pop(tier, None)
            else:
                slot.tier_failures.clear()
                slot.tier_open_until.clear()
                slot.tier_last_error.clear()

    def record_failure(
        self,
        slot: Slot,
        *,
        status: int | None = None,
        reason: str = "",
        retry_after: float | None = None,
        tier: str | None = None,
    ) -> None:
        now = self.clock()
        with self.lock:
            if status == 401:
                slot.reauth = True
                slot.reauth_mtime = slot.session_mtime
                slot.last_error = "401: sign-in needed"
            elif status == 429:
                wait = min(MAX_RATE_LIMIT_SECONDS, max(1.0, retry_after or DEFAULT_RATE_LIMIT_SECONDS))
                slot.cooldown_until = max(slot.cooldown_until, now + wait)
                slot.last_error = f"429: cooling down {wait:.0f}s"
            elif tier and status in (502, 503, 504):
                # Upstream model-tier failure (e.g. Neon returning 503): trip the circuit for
                # that tier only so healthy tiers like Helium and Auto stay available on this slot.
                count = slot.tier_failures.get(tier, 0) + 1
                slot.tier_failures[tier] = count
                label = TIER_LABELS.get(tier, tier)
                err = redact(reason or f"HTTP {status} ({label})")[:200]
                slot.tier_last_error[tier] = err
                slot.last_error = err
                if count >= FAILURE_THRESHOLD:
                    slot.tier_open_until[tier] = now + CIRCUIT_OPEN_SECONDS
            else:
                slot._slot_failures += 1
                slot.last_error = redact(reason or (f"HTTP {status}" if status else "transport error"))[:200]
                if slot._slot_failures >= FAILURE_THRESHOLD:
                    slot.open_until = now + CIRCUIT_OPEN_SECONDS
            failures = slot.tier_failures.get(tier, slot.failures) if (tier and status in (502, 503, 504)) else slot.failures
            error = slot.last_error
        LOG.warning("slot %d failed (%s); consecutive failures=%d", slot.slot_id, error, failures)

    def authorized(self, headers: Iterable[tuple[str, str]], path: str) -> bool:
        presented: list[str] = []
        for key, value in headers:
            low = key.lower()
            if low in ("x-goog-api-key", "x-api-key", "api-key"):
                presented.append(value.strip())
            elif low == "authorization" and value.lower().startswith("bearer "):
                presented.append(value[7:].strip())
        for key, value in urllib.parse.parse_qsl(urllib.parse.urlsplit(path).query):
            if key == "key":
                presented.append(value)
        return any(
            secrets.compare_digest(p.encode(), k.encode()) for p in presented if p for k in self.api_keys
        )

    def translate(self, path: str, body: bytes, body_json: Any, model: str, slot: Slot) -> tuple[str, bytes]:
        """Path and body for `slot`: its API key in ?key=, its id for an opaque model id."""
        parts = urllib.parse.urlsplit(path)
        new_path, new_body, query = parts.path, body, parts.query
        target = self._slot_model_id(model, slot)
        if target and target != model:
            new_path = new_path.replace(f"/models/{model}", f"/models/{target}", 1)
            if isinstance(body_json, dict) and body_json.get("model") == model:
                new_body = json.dumps({**body_json, "model": target}).encode()
        pairs = urllib.parse.parse_qsl(query, keep_blank_values=True)
        if any(k == "key" for k, _ in pairs):
            query = urllib.parse.urlencode([(k, slot.api_key if k == "key" else v) for k, v in pairs])
        return urllib.parse.urlunsplit(("", "", new_path, query, "")), new_body

    @staticmethod
    def upstream_headers(headers: Iterable[tuple[str, str]], slot: Slot, conv_id: str) -> dict[str, str]:
        out: dict[str, str] = {}
        for key, value in headers:
            if key.lower() not in REQUEST_SKIP:
                out[key] = value
        out["x-goog-api-key"] = slot.api_key
        out["Authorization"] = f"Bearer {slot.api_key}"
        out[SINGLE_ATTEMPT_HEADER] = "1"
        if conv_id:
            out[CONVERSATION_HEADER] = conv_id
        return out

    def forward(
        self, method: str, path: str, headers: list[tuple[str, str]], body: bytes, downstream: Downstream
    ) -> int:
        """Routes one request; returns the HTTP status sent downstream."""
        self.reload()
        try:
            body_json = json.loads(body) if body else None
        except ValueError:
            body_json = None
        model = extract_model(path, body_json)
        tier = self.tier_for(model)
        response_deadline = (
            self.clock() + NEON_RESPONSE_HEADER_SECONDS
            if method == "POST" and tier == TIER_PRO else None
        )
        conv_id = next((v.strip() for k, v in headers if k.lower() == CONVERSATION_HEADER), "")
        msg_key = affinity_key(body_json)
        tried: list[int] = []
        last: tuple[int, list[tuple[str, str]], bytes] | None = None
        catalog_request = method == "GET" and urllib.parse.urlsplit(path).path.rstrip("/").endswith("/models")
        for attempt in range(MAX_ATTEMPTS):
            remaining = response_deadline - self.clock() if response_deadline is not None else None
            if remaining is not None and remaining <= UPSTREAM_CONNECT_SECONDS:
                break
            if catalog_request:
                slots = [s for s in self.eligible(tier) if s.slot_id not in tried]
                slot = max(slots, key=lambda s: len(s.models), default=None)
            else:
                slot = self.choose(tier, conv_id, msg_key, exclude=tried)
            if slot is None:
                break
            tried.append(slot.slot_id)
            owner = self.conv_owner.get(conv_id) if conv_id else None
            # A conversation id belongs to one slot: never hand it to another (failover included).
            send_conv = conv_id if conv_id and attempt == 0 and owner in (None, slot.slot_id) else ""
            up_path, up_body = self.translate(path, body, body_json, model, slot)
            up_headers = self.upstream_headers(headers, slot, send_conv)
            with self.lock:
                slot.inflight += 1
            try:
                try:
                    resp = self.opener(slot, method, up_path, up_headers, up_body, response_timeout=remaining)
                except (OSError, http.client.HTTPException) as exc:
                    if remaining is not None and isinstance(exc, TimeoutError):
                        self.record_failure(slot, status=504, tier=tier)
                        payload = _error_body(
                            504, "DEADLINE_EXCEEDED", "Gemini Web Neon did not respond before the router deadline."
                        )
                        last = (504, [], payload)
                        continue
                    self.record_failure(slot, reason=f"transport: {type(exc).__name__}")
                    last = (503, [], _error_body(503, "UNAVAILABLE", f"Gemini Web slot {slot.slot_id} is unreachable."))
                    continue
                status = int(resp.status)
                if status in FAILOVER_STATUSES:
                    resp_headers = list(resp.getheaders())
                    data = _drain(resp)
                    self.record_failure(
                        slot,
                        status=status,
                        retry_after=_retry_after_seconds(resp_headers, data),
                        tier=tier,
                    )
                    last = (status, resp_headers, data)
                    if status == 429 and b'"NEON_QUOTA_EXHAUSTED"' not in data and b'"neon_quota_exhausted"' not in data:
                        break
                    continue
                # Committed: from the first downstream byte on, nothing is retried.
                return self._relay(slot, resp, status, downstream, send_conv, tier=tier)
            finally:
                with self.lock:
                    slot.inflight -= 1
        if last is None:
            label = TIER_LABELS.get(tier or "", model or "this model")
            neon_slots = [s for s in self.slots.values() if s.logged_in and TIER_PRO in s.tiers]
            if tier == TIER_PRO and neon_slots and all(s.pro_remaining(self.clock()) == 0 for s in neon_slots):
                last = (429, [], _error_body(429, "NEON_QUOTA_EXHAUSTED", "Neon quota is exhausted on all signed-in Gemini Web accounts."))
            else:
                last = (
                    503,
                    [],
                    _error_body(503, "UNAVAILABLE", f"No signed-in, healthy Gemini Web account offers {label} right now. Retry shortly."),
                )
        status, resp_headers, data = last
        keep = [(k, v) for k, v in resp_headers if k.lower() in ("content-type", "retry-after")]
        if not any(k.lower() == "content-type" for k, _ in keep):
            keep.append(("Content-Type", "application/json"))
        keep.append(("Content-Length", str(len(data))))
        downstream.start(status, keep)
        downstream.write(data)
        return status

    def _relay(
        self,
        slot: Slot,
        resp: Any,
        status: int,
        downstream: Downstream,
        sent_conv: str,
        *,
        tier: str | None = None,
    ) -> int:
        resp_headers = list(resp.getheaders())
        new_conv = next((v.strip() for k, v in resp_headers if k.lower() == CONVERSATION_HEADER), "")
        upstream_ok = True
        try:
            downstream.start(status, [(k, v) for k, v in resp_headers if k.lower() not in RESPONSE_SKIP])
            while True:
                try:
                    chunk = _read_chunk(resp)
                except (OSError, http.client.HTTPException) as exc:
                    upstream_ok = False
                    self.record_failure(slot, reason=f"stream: {type(exc).__name__}")
                    break
                if not chunk:
                    break
                downstream.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client went away
        finally:
            _close(resp)
        if upstream_ok and status < 400:
            self.record_success(slot, tier=tier)
            with self.lock:
                for cid in (sent_conv, new_conv):
                    if cid:
                        self._remember(self.conv_owner, cid, slot.slot_id)
        return status

    def health(self) -> dict[str, Any]:
        now = self.clock()
        with self.lock:
            slots = [s.public(now) for s in sorted(self.slots.values(), key=lambda s: s.port)]
        tiers = {TIER_LABELS[t]: [s.slot_id for s in self.eligible(t, now)] for t in (TIER_PRO, TIER_FAST, TIER_FLASH)}
        return {
            "ok": bool(tiers["Auto"]),
            "logged_in": any(s["logged_in"] for s in slots),
            "tiers": tiers,
            "slots": slots,
            "checked_at": _now_iso(),
        }


class HandlerDownstream(Downstream):
    def __init__(self, handler: BaseHTTPRequestHandler) -> None:
        self.handler = handler

    def start(self, status: int, headers: list[tuple[str, str]]) -> None:
        h = self.handler
        h.send_response(status)
        for key, value in headers:
            h.send_header(key, value)
        h.send_header("Connection", "close")
        h.end_headers()

    def write(self, data: bytes) -> None:
        self.handler.wfile.write(data)
        self.handler.wfile.flush()


class RouterHandler(BaseHTTPRequestHandler):
    # HTTP/1.0 + Connection: close lets streamed bodies end at EOF without re-chunking.
    protocol_version = "HTTP/1.0"
    server_version = "AGXRouter/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        LOG.info("%s", redact(format % args))

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", self.headers.get("Access-Control-Request-Headers") or "*")
        self.end_headers()

    def _handle(self, method: str) -> None:
        router: Router = self.server.router  # type: ignore[attr-defined]
        downstream = HandlerDownstream(self)
        try:
            if method == "GET" and urllib.parse.urlsplit(self.path).path in ("/health", "/healthz"):
                router.reload()
                data = json.dumps(router.health()).encode()
                downstream.start(200, [("Content-Type", "application/json"), ("Content-Length", str(len(data)))])
                downstream.write(data)
                return
            headers = list(self.headers.items())
            if not router.authorized(headers, self.path):
                data = _error_body(401, "UNAUTHENTICATED", "Missing or invalid AGX router API key.")
                downstream.start(401, [("Content-Type", "application/json"), ("Content-Length", str(len(data)))])
                downstream.write(data)
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            body = self.rfile.read(length) if length > 0 else b""
            router.forward(method, self.path, headers, body, downstream)
        except (BrokenPipeError, ConnectionResetError):
            pass


class RouterServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], router: Router) -> None:
        super().__init__(address, RouterHandler)
        self.router = router


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AGX Google Gemini Web account router")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--accounts", default=str(DEFAULT_ACCOUNTS))
    parser.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    parser.add_argument("--slots", type=int, nargs="+", help="Only route to these configured account slots.")
    parser.add_argument("--log-level", default=os.environ.get("AGX_ROUTER_LOG_LEVEL", "INFO"))
    args = parser.parse_args(argv)
    logging.basicConfig(
        stream=sys.stderr,
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    router = Router(args.accounts, args.state_dir, allowed_slots=set(args.slots) if args.slots else None)
    router.ensure_config(args.host, args.port)
    router.reload(force=True)
    server = RouterServer((args.host, args.port), router)
    stop = threading.Event()

    def resync() -> None:
        while not stop.is_set():
            try:
                router.reload(force=True)
                router.refresh_neon_quota()
            except Exception as exc:  # noqa: BLE001
                LOG.warning("resync failed: %s", type(exc).__name__)
            stop.wait(SYNC_INTERVAL_SECONDS)

    threading.Thread(target=resync, name="agx-router-sync", daemon=True).start()
    health = router.health()
    LOG.info("listening on %s:%d; %d slots; eligible %s", args.host, args.port, len(health["slots"]), health["tiers"])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
