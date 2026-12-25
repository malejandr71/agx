"""Gemini Web backend on `gemini_webapi` for the local gateway.

The gateway's original path (BG3 GraphQL `executeSubscription` over plain curl/urllib) is not
what the Gemini app sends any more. Google answers it slowly or not at all for Pro models
(Neon stays in ROUTED until the stream is cut), and treats it as automated traffic. The Gemini
app itself sends `StreamGenerate`; `gemini_webapi` speaks that endpoint with a Chrome TLS
fingerprint, reconnects while the model is still thinking, and rotates `__Secure-1PSIDTS`
before it expires, so the account's cookies behave like an API credential.

One client per gateway process (one AGX account). It runs on its own asyncio loop thread and
serves the gateway's request threads through `stream_turn`, which returns the same result shape
as `agx_cli.stream_gemini_turn`.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


# Gemini Web turns every URL it writes into a Markdown link, "[http://x](http://x)", even inside
# code and tool-call arguments, so commands and file edits written through tools get corrupted
# (and the model cannot write the plain URL back: every attempt is wrapped again). The Gemini app
# also adds its own UI markup that no API client renders. Both are undone here.
_AUTOLINK_RE = re.compile(r"\[([^\[\]\n]{1,2048})\]\((https?://[^\s()]{1,2048})\)")
_LINK_START_TAIL_RE = re.compile(r"\[[^\[\]\n]{0,2048}(?:\](?:\([^\s()]{0,2048})?)?$")
_APP_BLOCK_RE = re.compile(r"\n*<ElicitationsGroup\b.*?</ElicitationsGroup>[ \t]*", re.S)
_APP_IMAGE_RE = re.compile(r"\n*<Image\b[^>]*\bsrc=\"image_agent_tag_[^\"]*\"[^>]*/?>[ \t]*")
_APP_FOOTER = "This response has been reviewed and confirmed to be 100% correct."
_APP_TAG_STARTS = ("<ElicitationsGroup", "<Image")


def _link_key(value: str) -> str:
    value = value.strip().lower()
    for scheme in ("https://", "http://"):
        if value.startswith(scheme):
            value = value[len(scheme):]
            break
    return value.rstrip("/")


def _unwrap_autolink(match: re.Match[str]) -> str:
    label, href = match.group(1), match.group(2)
    return label if _link_key(label) == _link_key(href) else match.group(0)


def clean_gemini_text(text: str, final: bool = True) -> str:
    """Removes Gemini Web's automatic URL links and app-only markup.

    For a streaming snapshot (`final=False`) the tail that may still turn into a link or a tag is
    held back, so every snapshot stays a prefix of the next one.
    """
    if not text:
        return text
    if not final:
        cut = len(text)
        bracket = text.rfind("[")
        if bracket != -1 and _LINK_START_TAIL_RE.match(text, bracket):
            cut = bracket
        angle = text.rfind("<")
        if angle != -1:
            tail = text[angle:]
            if tail.startswith("<ElicitationsGroup") and "</ElicitationsGroup>" not in tail:
                cut = min(cut, angle)
            elif any(tag.startswith(tail) or (tail.startswith(tag) and ">" not in tail) for tag in _APP_TAG_STARTS):
                cut = min(cut, angle)
        group = text.rfind("<ElicitationsGroup")
        if group != -1 and "</ElicitationsGroup>" not in text[group:]:
            cut = min(cut, group)
        line_start = text.rfind("\n", 0, cut) + 1
        last_line = text[line_start:cut].strip()
        if last_line and _APP_FOOTER.startswith(last_line):
            cut = line_start
        text = text[:cut]
    prev = None
    while prev != text:
        prev = text
        text = _AUTOLINK_RE.sub(_unwrap_autolink, text)
    stripped = _APP_IMAGE_RE.sub("", _APP_BLOCK_RE.sub("", text)).replace(_APP_FOOTER, "")
    if stripped != text:
        text = stripped.rstrip() if final else stripped
    # Trailing whitespace waits for the next text: app markup removed later takes it along.
    return text if final else text.rstrip()

try:  # pragma: no cover - availability depends on the gateway's interpreter
    from gemini_webapi import GeminiClient
    from gemini_webapi.client import ChatSession

    AVAILABLE = True
    _IMPORT_ERROR = ""
except Exception as exc:  # noqa: BLE001
    AVAILABLE = False
    _IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

# Cookies the client may rotate and that AGX keeps in cookie.txt.
_PERSISTED_COOKIES = (
    "__Secure-1PSID",
    "__Secure-3PSID",
    "__Secure-1PSIDTS",
    "__Secure-3PSIDTS",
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
    "NID",
    "AEC",
    "GOOGLE_ABUSE_EXEMPTION",
)

# Gemini Web's thinking levels (requestedThinkingLevel numbers): Low = Standard, High = Extended.
_THINKING_LEVELS = {"low": 1, "standard": 1, "medium": 4, "high": 2, "extended": 2, "minimal": 1}


# TLS fingerprints to try, newest first. Some networks reset the large post-quantum Chrome
# ClientHello (chrome136+, including chrome145) mid-stream even when GET / succeeds, so chrome131
# is the default and newer fingerprints can still be opted into via AGX_WEBAPI_IMPERSONATE.
_IMPERSONATIONS = tuple(
    x.strip()
    for x in os.environ.get("AGX_WEBAPI_IMPERSONATE", "chrome131,chrome124,chrome").split(",")
    if x.strip()
)


def pick_impersonation() -> str:
    """The newest browser fingerprint whose TLS handshake with Gemini succeeds on this network."""
    from curl_cffi import requests as cffi_requests

    for name in _IMPERSONATIONS:
        for _ in range(2):
            try:
                cffi_requests.get(
                    "https://gemini.google.com/", impersonate=name, timeout=12, allow_redirects=False
                )
                return name
            except Exception:  # noqa: BLE001
                continue
    return _IMPERSONATIONS[-1]


def thinking_level_number(effort: str | None) -> int | None:
    return _THINKING_LEVELS.get((effort or "").strip().lower())


def supports_thinking_effort(effort: str | None) -> bool:
    if not effort or effort == "auto":
        return True
    level = thinking_level_number(effort)
    return level is not None and (level != 4 or _LEVEL_PASSTHROUGH or _NEW_API)


class WebApiError(RuntimeError):
    def __init__(self, message: str, *, http_status: str = "502", code: str = "UNAVAILABLE") -> None:
        super().__init__(message)
        self.http_status = http_status
        self.code = code


def _parse_cookie_file(path: Path) -> dict[str, str]:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return {}
    cookies: dict[str, str] = {}
    for item in raw.replace("\n", ";").split(";"):
        name, sep, value = item.strip().partition("=")
        if sep and name:
            cookies[name.strip()] = value.strip()
    return cookies


class WebApiBackend:
    def __init__(self, agx_home: str | Path) -> None:
        self.home = Path(agx_home).expanduser()
        self.cookie_file = self.home / "cookie.txt"
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="agx-webapi", daemon=True)
        self._thread.start()
        self._client: Any = None
        self._client_cookie_mtime = 0.0
        self._own_write_mtime = 0.0
        # Bumped for every new GeminiClient so a stale failure never evicts a newer client.
        self._client_generation = 0
        # cookie.txt mtime whose session Google reported as signed out; skip re-opening it.
        self._signed_out_mtime = 0.0
        self._init_lock: asyncio.Lock | None = None
        self.last_init_error = ""
        self.impersonation = ""
        # Pace each account like one person using Gemini (max 2 concurrent turns per slot;
        # gemini_webapi's _active_streams guard avoids closing a session while a sibling turn is active).
        self._concurrency = max(1, int(os.environ.get("AGX_WEBAPI_CONCURRENCY", "2") or 2))
        self._helper_spacing = float(os.environ.get("AGX_WEBAPI_HELPER_SPACING", "8") or 8)
        self._slots: asyncio.Semaphore | None = None
        self._helper_lock: asyncio.Lock | None = None
        self._last_helper_start = 0.0
        self._quota_lock = asyncio.Lock()
        self._quota_checked = 0.0
        self._quota_client: Any = None
        self._usage_cache: tuple[float, float, dict[str, Any]] | None = None
        # (checked_at, quotas) read by pro_quota_error; refreshed in the background.
        self._quota_cache: tuple[float, dict[str, Any]] | None = None
        self._quota_refresh: Any = None
        self._quota_refresh_lock = threading.Lock()

    # ------------------------------------------------------------------- quota
    async def _client_quotas(self, client: Any) -> dict[str, Any]:
        async with self._quota_lock:
            if client is not self._quota_client or time.monotonic() - self._quota_checked >= _QUOTA_REFRESH_SECONDS:
                try:
                    await asyncio.wait_for(_refresh_quota(client), timeout=_QUOTA_WAIT_SECONDS)
                except Exception:  # noqa: BLE001 - keep the previous quota on transient errors
                    return dict(getattr(client, "_quotas", {}) or {})
                if client is self._client:
                    self._quota_client = client
                    self._quota_checked = time.monotonic()
                    self._quota_cache = (self._quota_checked, dict(getattr(client, "_quotas", {}) or {}))
            return dict(getattr(client, "_quotas", {}) or {})

    async def _usage(self) -> dict[str, Any]:
        client = await self._ensure_client()
        try:
            await _refresh_usage(client)
        except Exception:  # noqa: BLE001 - report the buckets even when usage windows fail
            pass
        quotas = await self._client_quotas(client)
        info = dict(getattr(client, "_usage_info", {}) or {})
        windows = []
        for key, mins in (("current_5h", 300), ("weekly", 7 * 24 * 60)):
            metric = info.get(key)
            if not isinstance(metric, dict):
                continue
            level = metric.get("usage_level")
            windows.append({
                "id": key,
                "windowMinutes": mins,
                "usedPercent": round(float(level) * 100, 1) if isinstance(level, (int, float)) else None,
                "resetsAt": metric.get("reset_at"),
            })
        buckets = []
        labels = {4: "Gemini Pro", 11: "Gemini Flash", 15: "Gemini Flash Thinking"}
        for key, quota in quotas.items():
            if key in ("extra", "usage_info") or not isinstance(quota, dict):
                continue
            total, remaining = quota.get("total"), quota.get("remaining")
            reset = quota.get("reset_time")
            buckets.append({
                "id": key,
                "label": labels.get(quota.get("action_id"), str(quota.get("label") or key)),
                "actionId": quota.get("action_id"),
                "total": total,
                "remaining": remaining,
                "usedPercent": round(100 * (1 - remaining / total), 1)
                if isinstance(total, (int, float)) and total > 0 and isinstance(remaining, (int, float))
                else quota.get("usage_percentage"),
                "resetsAt": datetime.fromtimestamp(float(reset)).astimezone().isoformat() if reset else None,
            })
        tier = info.get("tier") if isinstance(info.get("tier"), dict) else {}
        return {
            "checkedAt": datetime.now().astimezone().isoformat(),
            "tier": tier.get("label"),
            "windows": windows,
            "buckets": buckets,
        }

    def _cookie_mtime(self) -> float | None:
        try:
            return self.cookie_file.stat().st_mtime
        except OSError:
            return None

    def _session_state_is_signed_out(self, cookie_mtime: float) -> bool:
        """True when session_state.json already recorded logged_in=False for this cookie.txt."""
        state_file = self.home / "session_state.json"
        try:
            state_stat = state_file.stat()
            if state_stat.st_mtime < cookie_mtime:
                return False
            data = json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return False
        return isinstance(data, dict) and data.get("logged_in") is False

    def usage_snapshot(self) -> dict[str, Any]:
        """The account's usage windows and quota buckets; cached for a minute."""
        mtime = self._cookie_mtime()
        if mtime is None:
            return {
                "error": "WebApiError: Gemini Web is signed out for this account (no cookie.txt). Sign in with Google.",
                "windows": [],
                "buckets": [],
            }
        if mtime == self._signed_out_mtime or self._session_state_is_signed_out(mtime):
            self._signed_out_mtime = mtime
            return {
                "error": f"WebApiError: {SIGNED_OUT_MESSAGE}",
                "windows": [],
                "buckets": [],
            }
        cached = self._usage_cache
        if cached is not None:
            cached_at, cached_mtime, cached_snap = cached
            ttl = 30 if cached_snap.get("error") else 60
            if cached_mtime == mtime and time.monotonic() - cached_at < ttl:
                return cached_snap
        try:
            snap = asyncio.run_coroutine_threadsafe(self._usage(), self._loop).result(timeout=45)
        except Exception as exc:  # noqa: BLE001
            snap = {"error": f"{type(exc).__name__}: {exc}"[:300], "windows": [], "buckets": []}
        self._usage_cache = (time.monotonic(), mtime, snap)
        return snap

    def pro_quota_error(self) -> dict[str, Any] | None:
        """A 429 result when this account's Gemini Pro quota is used up, else None.

        Past the limit Gemini Web keeps answering Pro requests with a weaker model under the same
        name, which an agent cannot work with, so the request is refused with the reset time.
        """
        t0 = time.monotonic()
        try:
            quota = self._cached_exhausted_quota(4)
        except Exception:  # noqa: BLE001 - never block a request on the quota check itself
            return None
        if not quota:
            return None
        when = ""
        if quota.get("reset_time"):
            try:
                when = " until " + time.strftime("%H:%M", time.localtime(float(quota["reset_time"])))
            except (TypeError, ValueError, OverflowError):
                when = ""
        result = _failure(
            "429",
            "RESOURCE_EXHAUSTED",
            f"This Gemini Web account has used its Gemini Pro (Neon) quota{when}. Past the limit "
            "Gemini answers with a weaker model, so the gateway stops instead. Switch this thread "
            "to another Gemini Web account, or wait for the reset.",
            t0,
        )
        result["quota_exhausted"] = True
        return result

    # ------------------------------------------------------------- quota cache
    @staticmethod
    def _exhausted_in(quotas: dict[str, Any], action_id: int) -> dict[str, Any] | None:
        """The used-up bucket for `action_id` among `quotas`, else None."""
        for key, quota in dict(quotas or {}).items():
            if key in ("extra", "usage_info") or not isinstance(quota, dict):
                continue
            if quota.get("action_id") != action_id:
                continue
            usage = quota.get("usage_percentage")
            total, remaining = quota.get("total"), quota.get("remaining")
            used_up = (isinstance(usage, (int, float)) and usage >= 100) or (
                isinstance(total, int) and total > 0 and remaining == 0
            )
            reset = quota.get("reset_time")
            if used_up and (not reset or reset > time.time()):
                return quota
        return None

    async def _refresh_quota(self) -> dict[str, Any] | None:
        """Re-reads the quota buckets on the open client; never opens a session itself."""
        client = self._client
        if client is None:
            return None
        return await self._client_quotas(client)

    def _start_quota_refresh(self) -> tuple[Any, bool]:
        """(future, started_now); at most one quota refresh is in flight."""
        with self._quota_refresh_lock:
            fut = self._quota_refresh
            if fut is not None and not fut.done():
                return fut, False
            fut = asyncio.run_coroutine_threadsafe(self._refresh_quota(), self._loop)
            self._quota_refresh = fut
            return fut, True

    def _cached_exhausted_quota(self, action_id: int) -> dict[str, Any] | None:
        """Answers from the cached quota; waits at most 3 s for a refresh, else assumes quota is left."""
        cache = self._quota_cache
        if cache is None or time.monotonic() - cache[0] > _QUOTA_REFRESH_SECONDS:
            fut, started = self._start_quota_refresh()
            if started:
                try:
                    snap = fut.result(timeout=min(3.0, _QUOTA_WAIT_SECONDS))
                except Exception:  # noqa: BLE001 - the refresh keeps running in the background
                    return None
                if snap is not None:
                    cache = (time.monotonic(), snap)
        if cache is None:
            return None
        return self._exhausted_in(cache[1], action_id)

    # ------------------------------------------------------------------ client
    async def _ensure_client(self) -> Any:
        if self._init_lock is None:
            self._init_lock = asyncio.Lock()
        async with self._init_lock:
            try:
                mtime = self.cookie_file.stat().st_mtime
            except OSError as exc:
                raise WebApiError(
                    "Gemini Web is signed out for this account (no cookie.txt). Sign in with Google.",
                    http_status="401",
                    code="UNAUTHENTICATED",
                ) from exc
            # A new sign-in or refresh wrote fresh cookies: start over with them.
            if mtime == self._signed_out_mtime or self._session_state_is_signed_out(mtime):
                self._signed_out_mtime = mtime
                raise WebApiError(SIGNED_OUT_MESSAGE, http_status="401", code="UNAUTHENTICATED")
            changed_outside = mtime != self._client_cookie_mtime and mtime != self._own_write_mtime
            if self._client is not None and not changed_outside:
                return self._client
            if self._client is not None:
                try:
                    await self._client.close()
                except Exception:  # noqa: BLE001
                    pass
                self._client = None
            cookies = _parse_cookie_file(self.cookie_file)
            if not cookies.get("__Secure-1PSID"):
                raise WebApiError(
                    "Gemini Web is signed out for this account. Sign in with Google.",
                    http_status="401",
                    code="UNAUTHENTICATED",
                )
            last_exc: Exception | None = None
            for attempt in range(5):
                if not self.impersonation:
                    self.impersonation = await asyncio.to_thread(pick_impersonation)
                client = _new_gemini_client(cookies)
                if not _NEW_API:
                    client.cookies = cookies
                try:
                    # Opening the session is a handful of short requests. A connection this network
                    # drops silently would otherwise wait out the full request timeout on each.
                    await asyncio.wait_for(
                        client.init(
                            impersonate=self.impersonation,
                            # Also the longest silence tolerated while the model thinks; after it the
                            # library reconnects and reads the finished turn from the conversation.
                            timeout=450,
                            auto_close=False,
                            auto_refresh=True,
                            **_init_extra_kwargs(),
                            watchdog_timeout=120,
                            verbose=False,
                        ),
                        timeout=75,
                    )
                    last_exc = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    self.impersonation = ""
                    try:
                        await client.close()
                    except Exception:  # noqa: BLE001
                        pass
                    low = str(exc).lower()
                    if "auth" in low or "cookie" in low:
                        break
            if last_exc is not None:
                exc = last_exc
                self.last_init_error = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                auth = "auth" in str(exc).lower() or "cookie" in str(exc).lower()
                if auth:
                    self._signed_out_mtime = mtime
                    await asyncio.to_thread(_mark_signed_out)
                raise WebApiError(
                    f"Could not open the Gemini Web session: {self.last_init_error[:300]}",
                    http_status="401" if auth else "503",
                    code="UNAUTHENTICATED" if auth else "UNAVAILABLE",
                ) from exc
            # An expired or revoked session still opens, as a signed-out guest that only has Auto.
            # Requests for the account's models would then fail as "Unknown model name"; report
            # the sign-out instead, and record it so T3 shows the account as signed out.
            if _is_signed_out(client):
                try:
                    await client.close()
                except Exception:  # noqa: BLE001
                    pass
                self._signed_out_mtime = mtime
                self.last_init_error = SIGNED_OUT_MESSAGE
                await asyncio.to_thread(_mark_signed_out)
                raise WebApiError(SIGNED_OUT_MESSAGE, http_status="401", code="UNAUTHENTICATED")
            self._client = client
            self._client_generation += 1
            self._client_cookie_mtime = mtime
            self.last_init_error = ""
            return client

    def _persist_rotated_cookies(self) -> None:
        """Write cookies the client rotated back to cookie.txt so every AGX tool shares them."""
        client = self._client
        if client is None:
            return
        try:
            current = _parse_cookie_file(self.cookie_file)
            jar = client.cookies
            updated = dict(current)
            for name in _PERSISTED_COOKIES:
                value = None
                try:
                    value = jar.get(name, domain=".google.com") or jar.get(name)
                except Exception:  # noqa: BLE001
                    try:
                        value = jar.get(name)
                    except Exception:  # noqa: BLE001
                        value = None
                if value:
                    updated[name] = str(value)
            if updated == current:
                return
            text = "; ".join(f"{k}={v}" for k, v in updated.items()) + "\n"
            tmp = self.cookie_file.with_suffix(".txt.tmp")
            tmp.write_text(text, encoding="utf-8")
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.cookie_file)
            self._own_write_mtime = self.cookie_file.stat().st_mtime
            self._client_cookie_mtime = self._own_write_mtime
        except Exception:  # noqa: BLE001
            pass

    # -------------------------------------------------------------------- turn
    async def _run(
        self,
        prompt: str,
        model_id: str,
        effort: str | None,
        conversation: tuple[str, str, str] | None,
        on_frame: Callable[[dict[str, Any], dict[str, Any]], None] | None,
        cancel_event: threading.Event | None,
        files: list[str] | None = None,
    ) -> dict[str, Any]:
        if self._slots is None:
            self._slots = asyncio.Semaphore(self._concurrency)
            self._helper_lock = asyncio.Lock()
        async with self._slots:
            if conversation is None and len(prompt) < 4000 and not files:
                # A short one-off request (web search, title, summary): keep them spaced out.
                async with self._helper_lock:
                    wait = self._last_helper_start + self._helper_spacing - time.monotonic()
                    if wait > 0:
                        await asyncio.sleep(wait)
                    self._last_helper_start = time.monotonic()
            return await self._run_turn(
                prompt, model_id, effort, conversation, on_frame, cancel_event, files=files
            )

    async def _run_turn(
        self,
        prompt: str,
        model_id: str,
        effort: str | None,
        conversation: tuple[str, str, str] | None,
        on_frame: Callable[[dict[str, Any], dict[str, Any]], None] | None,
        cancel_event: threading.Event | None,
        files: list[str] | None = None,
    ) -> dict[str, Any]:
        client = await self._ensure_client()
        chat = ChatSession(client, model=model_id or None)
        if conversation and conversation[0]:
            chat.metadata = [conversation[0], conversation[1], conversation[2]]
        level = thinking_level_number(effort)
        # Retry policy is owned by WebApiBackend._stream_turn + agx_router, not gemini_webapi's
        # hidden @running(retry=5) 75s sleep loop.
        kwargs: dict[str, Any] = {} if _NEW_API else {"current_retry": 0}
        if level is not None:
            # gemini_webapi sends `2 if extended_thinking else 1`; the AGX patch passes the level through.
            if _NEW_API:
                kwargs["thinking_level"] = _LEVEL_NAMES.get(level, "low")
            else:
                kwargs["extended_thinking"] = level if _LEVEL_PASSTHROUGH else level == 2
        if files:
            kwargs["files"] = list(files)
        text = ""
        thoughts = ""
        output = None
        client._active_streams = getattr(client, "_active_streams", 0) + 1
        keepalive = asyncio.create_task(_keep_connection_busy(client)) if _KEEPALIVE_SECONDS > 0 else None
        try:
            async for output in chat.send_message_stream(prompt, **kwargs):
                text = output.text or text
                thoughts = output.thoughts or thoughts
                if on_frame is not None:
                    on_frame(
                        {
                            "phase": "STREAMING",
                            "text": clean_gemini_text(text, final=False),
                            "thoughts": [thoughts] if thoughts else [],
                            "conversationId": chat.cid,
                            "requestId": chat.rid,
                            "responseId": chat.rcid,
                        },
                        {},
                    )
                if cancel_event is not None and cancel_event.is_set():
                    break
        finally:
            if keepalive is not None:
                keepalive.cancel()
            client._active_streams = max(0, getattr(client, "_active_streams", 1) - 1)
        self._persist_rotated_cookies()
        return {
            "text": clean_gemini_text(text),
            "thoughts": [thoughts] if thoughts else [],
            "conversationId": chat.cid or "",
            "requestId": chat.rid or "",
            "responseId": chat.rcid or "",
        }

    async def _run_tracked(
        self,
        gen_box: list[Any],
        prompt: str,
        model_id: str,
        effort: str | None,
        conversation: Any,
        tracked: Callable[[dict[str, Any], dict[str, Any]], None],
        cancel_event: threading.Event | None,
        files: list[str] | None = None,
    ) -> Any:
        """Runs `_run`, recording which client generation serves the turn."""
        await self._ensure_client()
        gen_box[0] = self._client_generation
        if files:
            return await self._run(
                prompt, model_id, effort, conversation, tracked, cancel_event, files=files
            )
        return await self._run(prompt, model_id, effort, conversation, tracked, cancel_event)

    async def _evict_client(self, failed_generation: int | None) -> bool:
        """Closes the client a failed turn used, unless a newer client replaced it since.

        A late failure from an old client must never close the healthy client a retry opened.
        """
        if failed_generation is None:
            return False
        if self._init_lock is None:
            self._init_lock = asyncio.Lock()
        async with self._init_lock:
            if self._client is None or self._client_generation != failed_generation:
                return False
            client = self._client
            self._client = None
            self._client_cookie_mtime = 0.0
            self.impersonation = ""
        try:
            await client.close()
        except Exception:  # noqa: BLE001
            pass
        return True

    def _schedule_evict(self, failed_generation: int | None) -> Any:
        if failed_generation is None or self._loop.is_closed():
            return None
        coro = self._evict_client(failed_generation)
        try:
            return asyncio.run_coroutine_threadsafe(coro, self._loop)
        except RuntimeError:
            coro.close()
            return None

    @staticmethod
    def _await_turn(
        future: Any,
        remaining: float,
        t0: float,
        any_output: list[bool],
        last_chunk: list[float] | None = None,
        first_byte: float | None = None,
    ) -> Any:
        """Waits for the turn; raises _SilentTurn on a missed first byte or a stall between chunks."""
        deadline = time.monotonic() + remaining
        first_byte = _FIRST_BYTE_SECONDS if first_byte is None else first_byte
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError()
            try:
                return future.result(timeout=min(_POLL_SECONDS, left))
            except TimeoutError:
                if future.done():
                    return future.result(timeout=0)
                now = time.monotonic()
                if not any_output[0]:
                    if now - t0 > first_byte:
                        raise _SilentTurn(f"no output for {first_byte:.0f}s") from None
                elif last_chunk is not None and now - last_chunk[0] > _INTER_CHUNK_SECONDS:
                    raise _SilentTurn(f"no output for {_INTER_CHUNK_SECONDS:.0f}s mid-turn") from None

    def stream_turn(
        self,
        prompt: str,
        *,
        model_id: str = "",
        effort: str | None = None,
        conversation_id: str = "",
        parent_request_id: str = "",
        parent_response_id: str = "",
        timeout: float = 600,
        on_frame: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
        max_attempts: int = 2,
        files: list[str] | None = None,
    ) -> dict[str, Any]:
        """Runs one turn; returns the `agx_cli.stream_gemini_turn` result shape.

        A turn that produced no output (first-byte timeout, dropped TLS connection) is retried
        once on a fresh client with the same model when `max_attempts` allows. The account router
        passes max_attempts=1 so it can fail over to another account instead.
        """
        result = self._stream_turn(
            prompt,
            model_id=model_id,
            effort=effort,
            conversation_id=conversation_id,
            parent_request_id=parent_request_id,
            parent_response_id=parent_response_id,
            timeout=timeout,
            on_frame=on_frame,
            cancel_event=cancel_event,
            max_attempts=max_attempts,
            files=list(files) if files else None,
        )
        result.setdefault("channel", "webapi")
        return result

    def _stream_turn(
        self,
        prompt: str,
        *,
        model_id: str,
        effort: str | None,
        conversation_id: str,
        parent_request_id: str,
        parent_response_id: str,
        timeout: float,
        on_frame: Callable[[dict[str, Any], dict[str, Any]], None] | None,
        cancel_event: threading.Event | None,
        max_attempts: int,
        files: list[str] | None = None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        conversation = (
            (conversation_id, parent_request_id, parent_response_id) if conversation_id else None
        )
        turn_cap = _MAX_TURN_SECONDS
        if timeout and float(timeout) > 0:
            turn_cap = min(turn_cap, float(timeout))
        attempts = max(1, int(max_attempts or 1))
        fast_tls_retries = 0
        any_output = [False]
        last_chunk = [t0]
        failure: dict[str, Any] | None = None
        attempt = 0
        while attempt < attempts:
            if attempt:
                if time.monotonic() - t0 + _RETRY_BACKOFF_SECONDS >= _PRE_OUTPUT_BUDGET_SECONDS:
                    break
                time.sleep(_RETRY_BACKOFF_SECONDS)

            def tracked(snap: dict[str, Any], raw: dict[str, Any]) -> None:
                if snap.get("text") or snap.get("thoughts"):
                    any_output[0] = True
                    last_chunk[0] = time.monotonic()
                if on_frame is not None:
                    on_frame(snap, raw)

            gen_box: list[Any] = [None]
            future = asyncio.run_coroutine_threadsafe(
                self._run_tracked(
                    gen_box, prompt, model_id, effort, conversation, tracked, cancel_event, files=files
                ),
                self._loop,
            )
            attempt_t0 = time.monotonic()
            elapsed = attempt_t0 - t0
            remaining = max(1.0, turn_cap - elapsed)
            first_byte = max(1.0, min(_FIRST_BYTE_SECONDS, _PRE_OUTPUT_BUDGET_SECONDS - elapsed))
            try:
                out = self._await_turn(future, remaining, attempt_t0, any_output, last_chunk, first_byte)
            except _SilentTurn:
                future.cancel()
                self._schedule_evict(gen_box[0])
                if any_output[0]:
                    return _failure(
                        "503",
                        "UNAVAILABLE",
                        f"Gemini Web stopped sending for {_INTER_CHUNK_SECONDS:.0f}s mid-answer. "
                        "Retry the request.",
                        t0,
                    )
                failure = _failure(
                    "503",
                    "UNAVAILABLE",
                    f"Gemini Web sent nothing for {first_byte:.0f}s (the request was dropped). "
                    "Retry the request.",
                    t0,
                )
                # A retry after a silent attempt needs time to receive its own first response.
                retry_time = _PRE_OUTPUT_BUDGET_SECONDS - (time.monotonic() - t0) - _RETRY_BACKOFF_SECONDS
                if retry_time < first_byte:
                    return failure
                attempt += 1
                continue
            except TimeoutError:
                future.cancel()
                return {**_failure("504", "DEADLINE_EXCEEDED", "Gemini Web did not finish in time.", t0), "timed_out": True}
            except WebApiError as exc:
                return _failure(exc.http_status, exc.code, str(exc), t0)
            except Exception as exc:  # noqa: BLE001
                message = f"{type(exc).__name__}: {exc}"
                low = message.lower()
                dropped = any(m in low for m in _TRANSPORT_MARKERS) or "curl: (" in low or "connection" in low
                transient = (
                    dropped
                    or "temporary google service issue" in low
                    or "silently aborted" in low
                )
                if dropped:
                    # The TLS session is broken: the next attempt opens a new client.
                    self._schedule_evict(gen_box[0])
                status, code = _classify(message)
                if code == "UNAUTHENTICATED":
                    # Cookies were rejected: reload from disk (a refresh may have written new ones).
                    self._client_cookie_mtime = 0.0
                failure = _failure(status, code, message[:500], t0)
                attempt_elapsed = time.monotonic() - attempt_t0
                # AGX_ATTEMPT_LOG: one line per failed attempt (diagnostics only)
                print(f"webapi attempt {attempt} failed after {time.monotonic() - attempt_t0:.1f}s dropped={dropped} output={bool(any_output[0])} gen={gen_box[0]}: {message[:220]}", flush=True)
                fast_tls_reset = (
                    dropped
                    and not any_output[0]
                    and attempt_elapsed < 12.0
                    and any(
                        m in low
                        for m in (
                            "curl: (35)",
                            "ssl_error_syscall",
                            "connection reset",
                            "broken pipe",
                            "send failure",
                            "recv failure",
                        )
                    )
                )
                if fast_tls_reset and attempt + 1 >= attempts and fast_tls_retries < 2:
                    # Allow up to two fast local reconnects on instant TLS handshake resets even
                    # under router single-attempt mode so transient ISP bursts do not burn healthy slots.
                    fast_tls_retries += 1
                    attempts += 1
                if transient and status in ("502", "503", "504") and not any_output[0]:
                    attempt += 1
                    continue
                return failure
            return self._turn_result(out, t0, cancel_event)
        return failure or _failure("503", "UNAVAILABLE", "Gemini Web did not answer. Retry the request.", t0)

    @staticmethod
    def _turn_result(out: dict[str, Any], t0: float, cancel_event: threading.Event | None) -> dict[str, Any]:
        cancelled = bool(cancel_event is not None and cancel_event.is_set())
        summary = {
            "text": out["text"],
            "thoughts": out["thoughts"],
            "phases": ["ROUTED", "STREAMING", "COMPLETED"],
            "errors": [],
            "conversationId": out["conversationId"],
            "requestId": out["requestId"],
            "responseId": out["responseId"],
            "interactive_prompts": [],
        }
        return {
            "ok": True,
            "http_status": "200",
            "summary": summary,
            "elapsed": time.monotonic() - t0,
            "timed_out": False,
            "cancelled": cancelled,
            "channel": "webapi",
        }

SIGNED_OUT_MESSAGE = (
    "Gemini Web is signed out for this account: Google no longer accepts its saved session. "
    "Sign in with Google again for this account in T3 Code (Settings > Providers)."
)


def _is_signed_out(client: Any) -> bool:
    status = getattr(client, "account_status", None)
    return getattr(status, "name", "") == "UNAUTHENTICATED"


def _mark_signed_out() -> None:
    """Record the sign-out in session_state.json, which T3 reads for the account's status."""
    try:
        import agx_cli as ga

        state = ga.load_state()
        if state.get("logged_in") is not False:
            state["logged_in"] = False
            ga.save_state(state)
    except Exception:  # noqa: BLE001
        pass


_QUOTA_REFRESH_SECONDS = float(os.environ.get("AGX_QUOTA_REFRESH_SECONDS", "120") or 120)
# Turn deadlines (seconds). "First byte" is the first text OR thought chunk of an attempt.
# Neon can think silently for over a minute; a dead connection surfaces as a curl error long before
# this. Kept under the 150 s after which agx_acp gives up on a silent stream.
_FIRST_BYTE_SECONDS = float(os.environ.get("AGX_FIRST_BYTE_SECONDS", "145") or 145)
_INTER_CHUNK_SECONDS = float(os.environ.get("AGX_INTER_CHUNK_SECONDS", "120") or 120)
# All attempts before the first output share this budget; a retry after a fast failure gets the rest.
_PRE_OUTPUT_BUDGET_SECONDS = float(os.environ.get("AGX_PRE_OUTPUT_BUDGET_SECONDS", "148") or 148)
# Absolute cap for one turn unless the caller passes a smaller timeout.
_MAX_TURN_SECONDS = float(os.environ.get("AGX_MAX_TURN_SECONDS", "480") or 480)
# The request path never waits longer than this for a quota refresh.
_QUOTA_WAIT_SECONDS = min(3.0, float(os.environ.get("AGX_QUOTA_WAIT_SECONDS", "3") or 3))
_RETRY_BACKOFF_SECONDS = 1.0
_POLL_SECONDS = 1.0
# Old name, kept for anything that still reads it.
_SILENT_BUDGET_SECONDS = _FIRST_BYTE_SECONDS
# Transport failures that mean the client's TLS session is dead.
_TRANSPORT_MARKERS = (
    "curl: (35)",
    "curl: (56)",
    "connection reset",
    "connection closed abruptly",
    "ssl_error_syscall",
    "broken pipe",
    "send failure",
    "recv failure",
)


# Some routers proxy TCP and close any connection with no traffic for ~14 s, which kills a turn while
# the model is still thinking. TCP keepalive does not help (the router answers it itself), so a tiny
# request is multiplexed onto the turn's own HTTP/2 connection. 0 turns it off.
_KEEPALIVE_SECONDS = float(os.environ.get("AGX_KEEPALIVE_SECONDS", "5") or 0)
_KEEPALIVE_URL = "https://gemini.google.com/robots.txt"


async def _keep_connection_busy(client: Any) -> None:
    """Sends a small static request on the turn's connection until cancelled; never raises."""
    while True:
        await asyncio.sleep(_KEEPALIVE_SECONDS)
        session = getattr(client, "client", None)
        if session is None:  # closed, or reconnecting
            continue
        try:
            await session.get(_KEEPALIVE_URL, timeout=8)
        except Exception:  # noqa: BLE001 - the turn itself reports a broken connection
            pass


class _SilentTurn(Exception):
    pass


def _classify(message: str) -> tuple[str, str]:
    low = message.lower()
    if "usagelimit" in low or "usage limit" in low or "quota" in low:
        return "429", "RESOURCE_EXHAUSTED"
    if "auth" in low or "cookie" in low or "signed out" in low:
        return "401", "UNAUTHENTICATED"
    if "timeout" in low or "timed out" in low:
        return "504", "DEADLINE_EXCEEDED"
    if "blocked" in low or "temporarily" in low or "sorry" in low:
        return "429", "GOOGLE_VERIFICATION_REQUIRED"
    return "502", "UNAVAILABLE"


def _failure(http_status: str, code: str, message: str, t0: float) -> dict[str, Any]:
    return {
        "ok": False,
        "http_status": http_status,
        "summary": {"errors": [{"code": code, "message": message}], "phases": ["FAILED"]},
        "elapsed": time.monotonic() - t0,
        "timed_out": False,
        "cancelled": False,
        "stderr_text": message,
        "channel": "webapi",
    }


def _detect_level_passthrough() -> bool:
    if not AVAILABLE:
        return False
    try:
        import inspect

        import gemini_webapi.client as wc

        return "AGX_THINKING_LEVEL_PASSTHROUGH" in inspect.getsource(wc)
    except Exception:  # noqa: BLE001
        return False


_LEVEL_PASSTHROUGH = _detect_level_passthrough()

_BACKENDS: dict[str, WebApiBackend] = {}
_BACKENDS_LOCK = threading.Lock()


def uses_webapi() -> bool:
    return AVAILABLE and os.environ.get("AGX_BACKEND", "").strip().lower() != "bg3"


def backend_for(agx_home: str | Path) -> WebApiBackend | None:
    """The process-wide backend for an AGX home, or None when gemini_webapi is unavailable."""
    if not uses_webapi():
        return None
    key = str(Path(agx_home).expanduser())
    with _BACKENDS_LOCK:
        backend = _BACKENDS.get(key)
        if backend is None:
            backend = WebApiBackend(key)
            _BACKENDS[key] = backend
        return backend


def import_error() -> str:
    return _IMPORT_ERROR


# AGX_PR387_COMPAT: the backend runs on gemini_webapi 2.1.1 and on PR #387 (processSession +
# BotGuard). The installed library decides which call shapes are used, so switching venvs is
# enough to roll back.
def _detect_new_api() -> bool:
    try:
        import inspect
        from gemini_webapi.client import ChatSession as _ChatSession
        return "thinking_level" in inspect.signature(_ChatSession.send_message_stream).parameters
    except Exception:  # noqa: BLE001
        return False


_NEW_API = _detect_new_api()
_LEVEL_NAMES = {1: "low", 4: "medium", 2: "high"}


def _new_gemini_client(cookies: dict[str, str]) -> Any:
    from gemini_webapi import GeminiClient
    if _NEW_API:
        return GeminiClient(cookies=dict(cookies))
    return GeminiClient(cookies.get("__Secure-1PSID"), cookies.get("__Secure-1PSIDTS"))


def _init_extra_kwargs() -> dict[str, Any]:
    return {} if _NEW_API else {"refresh_interval": 540}


async def _refresh_quota(client: Any) -> Any:
    fn = getattr(client, "_fetch_quota", None)
    if fn is not None:
        return await fn()
    return await _fetch_legacy_quotas(client)


# PR #387 dropped the per-model quota RPC (CHECK_GEMINI_QUOTA). Gemini Web still answers it, and
# pro_quota_error plus the router's slot choice depend on it, so AGX sends it itself and fills
# client._quotas in the 2.1.1 shape.
_LEGACY_QUOTA_RPC = "qpEbW"
_LEGACY_QUOTA_PAYLOADS = (("[[[1,11],[2,11],[6,11]]]", "Flash"), ("[[[1,4],[6,6],[1,15]]]", "Pro"))
_LEGACY_QUOTA_LABELS = {4: "Gemini Pro", 11: "Gemini Flash", 15: "Gemini Flash Thinking"}


def _nested(value: Any, path: list[int], default: Any = None) -> Any:
    for idx in path:
        if not isinstance(value, list) or idx >= len(value):
            return default
        value = value[idx]
    return default if value is None else value


async def _fetch_legacy_quotas(client: Any) -> dict[str, Any]:
    from gemini_webapi.types.grpc import RPCData
    quotas = dict(getattr(client, "_quotas", {}) or {})
    for payload, category in _LEGACY_QUOTA_PAYLOADS:
        rpc = RPCData.model_construct(rpcid=_LEGACY_QUOTA_RPC, payload=payload, identifier="generic")
        response = await client._batch_execute([rpc], close_on_error=False)
        for body in client._parse_rpc_results(response.text, _LEGACY_QUOTA_RPC):
            items = _nested(body, [0])
            if not isinstance(items, list):
                continue
            for item in items:
                action_id = _nested(item, [0, 1])
                quota_id = "-".join(map(str, _nested(item, [0], []) or []))
                label = _LEGACY_QUOTA_LABELS.get(action_id, f"Gemini {category}")
                quotas[quota_id] = {
                    "usage_percentage": _nested(item, [2]),
                    "reset_time": _nested(item, [3, 0]),
                    "total": _nested(item, [4]),
                    "remaining": _nested(item, [5]),
                    "action_id": action_id,
                    "label": f"{label} [{quota_id}]",
                    "window": None,
                }
    client._quotas = quotas
    return quotas


async def _refresh_usage(client: Any) -> Any:
    fn = getattr(client, "_fetch_usage_info", None) or getattr(client, "fetch_usage_info", None)
    return await fn() if fn is not None else None
