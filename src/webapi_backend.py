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
_THINKING_LEVELS = {"low": 1, "standard": 1, "medium": 4, "high": 2, "extended": 2, "xhigh": 2, "max": 2}


# TLS fingerprints to try, newest first. Some networks reset the large post-quantum Chrome
# ClientHello (chrome136+), so the backend uses the newest one that connects.
_IMPERSONATIONS = tuple(
    x.strip()
    for x in os.environ.get("AGX_WEBAPI_IMPERSONATE", "chrome145,chrome131,chrome124,chrome").split(",")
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
        # cookie.txt mtime whose session Google reported as signed out; skip re-opening it.
        self._signed_out_mtime = 0.0
        self._init_lock: asyncio.Lock | None = None
        self.last_init_error = ""
        self.impersonation = ""
        # Pace each account like one person using Gemini. Antigravity's web search sends one
        # small request per query, sometimes dozens at once; a burst like that got an account
        # refused (Gemini code 1095) for hours.
        self._concurrency = max(1, int(os.environ.get("AGX_WEBAPI_CONCURRENCY", "2") or 2))
        self._helper_spacing = float(os.environ.get("AGX_WEBAPI_HELPER_SPACING", "8") or 8)
        self._slots: asyncio.Semaphore | None = None
        self._helper_lock: asyncio.Lock | None = None
        self._last_helper_start = 0.0
        self._quota_checked = 0.0
        self._quota_client: Any = None
        self._usage_cache: tuple[float, dict[str, Any]] | None = None

    # ------------------------------------------------------------------- quota
    async def _exhausted_quota(self, action_id: int) -> dict[str, Any] | None:
        """The account's quota bucket for `action_id` (4 = Gemini Pro) when it is used up."""
        client = await self._ensure_client()
        now = time.monotonic()
        if client is not self._quota_client or now - self._quota_checked > _QUOTA_REFRESH_SECONDS:
            self._quota_client = client
            self._quota_checked = now
            try:
                await client._fetch_quota()
            except Exception:  # noqa: BLE001 - keep the last known values
                pass
        for key, quota in dict(getattr(client, "_quotas", {}) or {}).items():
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

    async def _usage(self) -> dict[str, Any]:
        client = await self._ensure_client()
        for fetch in ("_fetch_usage_info", "_fetch_quota"):
            try:
                await getattr(client, fetch)()
            except Exception:  # noqa: BLE001 - report what is known
                pass
        self._quota_client = client
        self._quota_checked = time.monotonic()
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
        for key, quota in dict(getattr(client, "_quotas", {}) or {}).items():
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

    def usage_snapshot(self) -> dict[str, Any]:
        """The account's usage windows and quota buckets; cached for a minute."""
        cached = self._usage_cache
        if cached is not None and time.monotonic() - cached[0] < 60:
            return cached[1]
        try:
            snap = asyncio.run_coroutine_threadsafe(self._usage(), self._loop).result(timeout=45)
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}"[:300], "windows": [], "buckets": []}
        self._usage_cache = (time.monotonic(), snap)
        return snap

    def pro_quota_error(self) -> dict[str, Any] | None:
        """A 429 result when this account's Gemini Pro quota is used up, else None.

        Past the limit Gemini Web keeps answering Pro requests with a weaker model under the same
        name, which an agent cannot work with, so the request is refused with the reset time.
        """
        t0 = time.monotonic()
        try:
            quota = asyncio.run_coroutine_threadsafe(self._exhausted_quota(4), self._loop).result(timeout=40)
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
            if mtime == self._signed_out_mtime:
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
            for attempt in range(3):
                if not self.impersonation:
                    self.impersonation = await asyncio.to_thread(pick_impersonation)
                client = GeminiClient(cookies.get("__Secure-1PSID"), cookies.get("__Secure-1PSIDTS"))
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
                            refresh_interval=540,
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
    ) -> dict[str, Any]:
        if self._slots is None:
            self._slots = asyncio.Semaphore(self._concurrency)
            self._helper_lock = asyncio.Lock()
        async with self._slots:
            if conversation is None and len(prompt) < 4000:
                # A short one-off request (web search, title, summary): keep them spaced out.
                async with self._helper_lock:
                    wait = self._last_helper_start + self._helper_spacing - time.monotonic()
                    if wait > 0:
                        await asyncio.sleep(wait)
                    self._last_helper_start = time.monotonic()
            return await self._run_turn(prompt, model_id, effort, conversation, on_frame, cancel_event)

    async def _run_turn(
        self,
        prompt: str,
        model_id: str,
        effort: str | None,
        conversation: tuple[str, str, str] | None,
        on_frame: Callable[[dict[str, Any], dict[str, Any]], None] | None,
        cancel_event: threading.Event | None,
    ) -> dict[str, Any]:
        client = await self._ensure_client()
        chat = ChatSession(client, model=model_id or None)
        if conversation and conversation[0]:
            chat.metadata = [conversation[0], conversation[1], conversation[2]]
        level = thinking_level_number(effort)
        kwargs: dict[str, Any] = {}
        if level is not None:
            # gemini_webapi sends `2 if extended_thinking else 1`; the AGX patch passes the level through.
            kwargs["extended_thinking"] = level if _LEVEL_PASSTHROUGH else level == 2
        text = ""
        thoughts = ""
        output = None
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
        self._persist_rotated_cookies()
        return {
            "text": clean_gemini_text(text),
            "thoughts": [thoughts] if thoughts else [],
            "conversationId": chat.cid or "",
            "requestId": chat.rid or "",
            "responseId": chat.rcid or "",
        }

    @staticmethod
    def _await_turn(future: Any, remaining: float, t0: float, any_output: list[bool]) -> Any:
        """Waits for the turn, giving up once Gemini has sent nothing for the silence budget."""
        deadline = time.monotonic() + remaining
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError()
            try:
                return future.result(timeout=min(5.0, left))
            except TimeoutError:
                if future.done():
                    continue
                if not any_output[0] and time.monotonic() - t0 > _SILENT_BUDGET_SECONDS:
                    raise _SilentTurn() from None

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
    ) -> dict[str, Any]:
        """Runs one turn; returns the `agx_cli.stream_gemini_turn` result shape."""
        t0 = time.monotonic()
        conversation = (
            (conversation_id, parent_request_id, parent_response_id) if conversation_id else None
        )
        out = None
        # Dropped connections are retried for about 45 s (3 + 6 + 9 + 12 + 15): this network loses
        # gemini.google.com for 10-30 s at a time, and every account fails together while it does.
        attempts = 6
        any_output = [False]
        for attempt in range(attempts):
            if attempt:
                time.sleep(min(3.0 * attempt, 15.0))
            produced = [False]

            def tracked(snap: dict[str, Any], raw: dict[str, Any]) -> None:
                if snap.get("text"):
                    produced[0] = True
                if snap.get("text") or snap.get("thoughts"):
                    any_output[0] = True
                if on_frame is not None:
                    on_frame(snap, raw)

            future = asyncio.run_coroutine_threadsafe(
                self._run(prompt, model_id, effort, conversation, tracked, cancel_event), self._loop
            )
            remaining = max(30.0, timeout - (time.monotonic() - t0))
            try:
                out = self._await_turn(future, remaining, t0, any_output)
                break
            except _SilentTurn:
                future.cancel()
                return _failure(
                    "503",
                    "UNAVAILABLE",
                    f"Gemini Web sent nothing for {_SILENT_BUDGET_SECONDS:.0f}s (the request was "
                    "dropped). Retry the request.",
                    t0,
                )
            except (WebApiError, TimeoutError):
                raise_now = True
            except Exception as exc:  # noqa: BLE001
                message = f"{type(exc).__name__}: {exc}"
                # A dropped connection before any answer text: reconnect once on a new client.
                low = message.lower()
                transient = (
                    "connection" in low
                    or "curl: (" in low
                    # Gemini's own transient refusals (e.g. code 1095) usually clear on a retry.
                    or "temporary google service issue" in low
                    or "silently aborted" in low
                )
                # This network drops some connections outright; retry those on a new client.
                # Past the silence budget a retry would only keep the agent waiting: report it.
                silent_too_long = not any_output[0] and time.monotonic() - t0 > _SILENT_BUDGET_SECONDS
                raise_now = not (
                    transient and attempt < attempts - 1 and not produced[0] and not silent_too_long
                )
                if not raise_now:
                    self._client_cookie_mtime = 0.0
                    self.impersonation = ""
                    continue
            if raise_now:
                break
        try:
            if out is None:
                out = future.result(timeout=0)
        except WebApiError as exc:
            return _failure(exc.http_status, exc.code, str(exc), t0)
        except TimeoutError:
            future.cancel()
            return {**_failure("504", "DEADLINE_EXCEEDED", "Gemini Web did not finish in time.", t0), "timed_out": True}
        except Exception as exc:  # noqa: BLE001
            message = f"{type(exc).__name__}: {exc}"
            status, code = _classify(message)
            if "curl: (" in message.lower() or "connection" in message.lower():
                self.impersonation = ""
            if code == "UNAUTHENTICATED" or "curl: (" in message.lower() or "connection" in message.lower():
                # Cookies were rejected: reload from disk (a refresh may have written new ones).
                self._client_cookie_mtime = 0.0
            return _failure(status, code, message[:500], t0)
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


# Gemini Web sometimes drops a request without a word (often Neon). T3 stops an agent that shows
# nothing for 15 minutes, so a turn with no thoughts or text after this long is reported as a
# retryable failure; the gateway then sends Neon to Helium for a while.
_QUOTA_REFRESH_SECONDS = float(os.environ.get("AGX_QUOTA_REFRESH_SECONDS", "120") or 120)
_SILENT_BUDGET_SECONDS = float(os.environ.get("AGX_SILENT_BUDGET_SECONDS", "300") or 300)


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


def backend_for(agx_home: str | Path) -> WebApiBackend | None:
    """The process-wide backend for an AGX home, or None when gemini_webapi is unavailable."""
    if not AVAILABLE or os.environ.get("AGX_BACKEND", "").strip().lower() == "bg3":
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
