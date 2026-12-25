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
DECORATORS="$("$VENV/bin/python" -c 'import gemini_webapi.utils.decorators as d; print(d.__file__)')"
GET_TOKEN="$("$VENV/bin/python" -c 'import gemini_webapi.utils.get_access_token as g; print(g.__file__)')"
if ! grep -q "AGX_IPV4_NO_QUIC" "$GET_TOKEN"; then
  python3 - "$GET_TOKEN" <<'PY'
import sys, pathlib
p = pathlib.Path(sys.argv[1]); s = p.read_text()
s = s.replace("import re\n", "import asyncio\nimport re\n", 1)
s = s.replace("from curl_cffi import CurlFollow, CurlHttpVersion", "from curl_cffi import CurlFollow, CurlHttpVersion, CurlOpt", 1)
old_send = """async def _send_request(
    client: AsyncSession, cookies: dict | Cookies, verbose: bool = False
) -> Response:
    \"\"\"Send http request with provided cookies using a shared session.\"\"\"
    client.cookies.clear()
    if isinstance(cookies, Cookies):
        client.cookies.update(cookies)
    else:
        for k, v in cookies.items():
            client.cookies.set(k, v, domain=_COOKIE_DOMAIN, secure=True)

    response = await client.get(Endpoint.INIT, headers=Headers.GEMINI.value)
    if verbose:
        logger.debug(
            f"HTTP Request: GET {Endpoint.INIT} [{response.status_code}] (HTTP/{format_http_version(response.http_version)})"
        )
    response.raise_for_status()
    return response"""
new_send = """async def _send_request(
    client: AsyncSession, cookies: dict | Cookies, verbose: bool = False
) -> Response:
    \"\"\"Send http request with provided cookies using a shared session.\"\"\"
    last_exc: Exception | None = None
    for attempt in range(4):
        client.cookies.clear()
        if isinstance(cookies, Cookies):
            client.cookies.update(cookies)
        else:
            for k, v in cookies.items():
                client.cookies.set(k, v, domain=_COOKIE_DOMAIN, secure=True)
        try:
            response = await client.get(Endpoint.INIT, headers=Headers.GEMINI.value)
            if verbose:
                logger.debug(
                    f"HTTP Request: GET {Endpoint.INIT} [{response.status_code}] (HTTP/{format_http_version(response.http_version)})"
                )
            response.raise_for_status()
            return response
        except HTTPError:
            raise
        except (CurlConnectionError, CurlError, OSError) as exc:
            last_exc = exc
            if attempt == 3:
                raise
            await asyncio.sleep(0.4 * (attempt + 1))
    assert last_exc is not None
    raise last_exc"""
old_sess = """    client = AsyncSession(
        impersonate=impersonate,
        proxy=proxy,
        allow_redirects=CurlFollow.SAFE,
        http_version=CurlHttpVersion.NONE,
        verify=verify,
    )"""
new_sess = """    # AGX_IPV4_NO_QUIC: force IPv4 + HTTP/2 (preserves Chrome HTTP/2 ALPN fingerprint while
    # avoiding broken UDP QUIC/HTTP3 and unreachable IPv6).
    client = AsyncSession(
        impersonate=impersonate,
        proxy=proxy,
        allow_redirects=CurlFollow.SAFE,
        http_version=CurlHttpVersion.V2_0,
        curl_options={CurlOpt.IPRESOLVE: 1},
        verify=verify,
    )"""
if old_send not in s or old_sess not in s:
    sys.exit("unexpected gemini_webapi get_access_token.py source")
p.write_text(s.replace(old_send, new_send, 1).replace(old_sess, new_sess, 1))
PY
fi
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
if ! grep -q "impersonate=client.impersonate" "$DECORATORS"; then
  python3 - "$DECORATORS" <<'PY'
import sys, pathlib
p = pathlib.Path(sys.argv[1]); s = p.read_text()
old = "refresh_interval=client.refresh_interval,\n                            verbose=client.verbose,"
new = "refresh_interval=client.refresh_interval,\n                            impersonate=client.impersonate,\n                            verbose=client.verbose,"
old2 = "refresh_interval=client.refresh_interval,\n                        verbose=client.verbose,"
new2 = "refresh_interval=client.refresh_interval,\n                        impersonate=client.impersonate,\n                        verbose=client.verbose,"
if old not in s or old2 not in s:
    sys.exit("unexpected gemini_webapi decorators.py source")
p.write_text(s.replace(old, new, 1).replace(old2, new2, 1))
PY
fi
if ! grep -q AGX_STREAM_DROP_RECOVERY "$CLIENT"; then
  python3 - "$CLIENT" <<'PY'
import sys, pathlib
p = pathlib.Path(sys.argv[1]); s = p.read_text()
old_loop = """                    chunk_iterator = response.aiter_content().__aiter__()
                    while True:
                        stall_threshold = (
                            self.timeout
                            if (is_thinking or is_queueing)
                            else min(self.timeout, self.watchdog_timeout)
                        )
                        try:
                            chunk = await asyncio.wait_for(
                                chunk_iterator.__anext__(), timeout=stall_threshold + 5
                            )
                        except StopAsyncIteration:
                            break
                        except builtins.TimeoutError:
                            logger.debug(
                                f"[Watchdog] Socket idle for {stall_threshold + 5}s. Refreshing connection..."
                            )
                            await self.close()
                            break"""
new_loop = """                    stream_dropped = False
                    chunk_iterator = response.aiter_content().__aiter__()
                    while True:
                        stall_threshold = (
                            self.timeout
                            if (is_thinking or is_queueing)
                            else min(self.timeout, self.watchdog_timeout)
                        )
                        try:
                            chunk = await asyncio.wait_for(
                                chunk_iterator.__anext__(), timeout=stall_threshold + 5
                            )
                        except StopAsyncIteration:
                            break
                        except builtins.TimeoutError:
                            logger.debug(
                                f"[Watchdog] Socket idle for {stall_threshold + 5}s. Refreshing connection..."
                            )
                            await self.close()
                            break
                        except Exception as stream_exc:
                            # AGX_STREAM_DROP_RECOVERY: if the TLS stream drops after a cid was
                            # received, try read_chat(cid) recovery without closing an active sibling stream.
                            if getattr(self, "_active_streams", 1) <= 1:
                                await self.close()
                            if cid and self._check_account_status():
                                logger.debug(
                                    f"[Recovery] Stream interrupted after CID {cid} "
                                    f"({type(stream_exc).__name__}: {stream_exc}). Checking history..."
                                )
                                stream_dropped = True
                                break
                            raise"""
old_rec = """                    final_decoded = decoder.decode(b"", final=True)
                    if self.verbose:
                        _raw_response_parts.append(final_decoded)
                    parsed_parts = stream_parser.feed(final_decoded)
                    parsed_parts.extend(stream_parser.flush())
                    async for out in _process_parts(parsed_parts):
                        has_generated_text = True
                        yield out

                    if not is_completed or is_thinking or is_queueing:
                        # A known cid means the context was saved, but reading it back needs
                        # an account: a guest session has no history, so `read_chat` would
                        # refuse and surface the dropped stream as a "Permission denied"
                        # GeminiError - misleading, and not retryable. Guests fall through
                        # to the retryable branch below instead.
                        if cid and self._check_account_status():
                            logger.debug(
                                f"Stream incomplete. Checking conversation history for {cid}..."
                            )

                            # `is_final_chunk` is the strong signal that a turn was
                            # persisted, but not a necessary one: a capability refusal (e.g.
                            # video generation on an ineligible plan) ends the stream with a
                            # complete answer already in the conversation and no marker, and
                            # refusing to recover there made `@running(retry=5)` re-send the
                            # prompt six times for an answer that was already there. So
                            # recover on any known cid, on a short leash without the marker
                            # so a genuine abort still fails fast.
                            recovery_deadline = (
                                self.timeout
                                if is_final_chunk
                                else min(self.timeout, self.watchdog_timeout)
                            )

                            poll_start_time = time.time()

                            while True:
                                if (time.time() - poll_start_time) > recovery_deadline:
                                    logger.warning(
                                        f"[Recovery] Polling for {cid} timed out after {recovery_deadline}s."
                                    )
                                    await self.close()
                                    if has_generated_text:
                                        raise GeminiError(
                                            "The connection to Gemini was lost while generating the response, and recovery timed out. "
                                            "Please try sending your prompt again."
                                        )
                                    else:
                                        raise APIError(
                                            "read_chat polling timed out waiting for the model to finish. "
                                            "The original request may have been silently aborted by Google."
                                        )
                                await self._sync_activity()
                                recovered_history = await self.read_chat(cid)"""
new_rec = """                    if not stream_dropped:
                        final_decoded = decoder.decode(b"", final=True)
                        if self.verbose:
                            _raw_response_parts.append(final_decoded)
                        parsed_parts = stream_parser.feed(final_decoded)
                        parsed_parts.extend(stream_parser.flush())
                        async for out in _process_parts(parsed_parts):
                            has_generated_text = True
                            yield out

                    if not is_completed or is_thinking or is_queueing:
                        # A known cid means the context was saved, but reading it back needs
                        # an account: a guest session has no history, so `read_chat` would
                        # refuse and surface the dropped stream as a "Permission denied"
                        # GeminiError - misleading, and not retryable. Guests fall through
                        # to the retryable branch below instead.
                        if cid and self._check_account_status():
                            logger.debug(
                                f"Stream incomplete. Checking conversation history for {cid}..."
                            )

                            # `is_final_chunk` is the strong signal that a turn was
                            # persisted, but not a necessary one: a capability refusal (e.g.
                            # video generation on an ineligible plan) ends the stream with a
                            # complete answer already in the conversation and no marker, and
                            # refusing to recover there made `@running(retry=5)` re-send the
                            # prompt six times for an answer that was already there. So
                            # recover on any known cid, on a short leash without the marker
                            # so a genuine abort still fails fast.
                            if stream_dropped:
                                recovery_deadline = 30 if has_generated_text else 6
                                poll_sleep = 3
                            else:
                                recovery_deadline = (
                                    self.timeout
                                    if is_final_chunk
                                    else min(self.timeout, self.watchdog_timeout)
                                )
                                poll_sleep = sleep_time

                            poll_start_time: float | None = None
                            poll_count = 0

                            while True:
                                if (
                                    poll_start_time is not None
                                    and poll_count >= 2
                                    and (time.time() - poll_start_time) > recovery_deadline
                                ):
                                    logger.warning(
                                        f"[Recovery] Polling for {cid} timed out after {recovery_deadline}s."
                                    )
                                    await self.close()
                                    if has_generated_text:
                                        raise GeminiError(
                                            "The connection to Gemini was lost while generating the response, and recovery timed out. "
                                            "Please try sending your prompt again."
                                        )
                                    else:
                                        raise APIError(
                                            "read_chat polling timed out waiting for the model to finish. "
                                            "The original request may have been silently aborted by Google."
                                        )
                                await self._sync_activity()
                                recovered_history = await self.read_chat(cid)
                                if poll_start_time is None:
                                    poll_start_time = time.time()
                                poll_count += 1"""
old_sleep = """                                logger.debug(
                                    f"[Recovery] Response not ready, waiting {sleep_time}s..."
                                )
                                await asyncio.sleep(sleep_time)"""
new_sleep = """                                logger.debug(
                                    f"[Recovery] Response not ready, waiting {poll_sleep}s..."
                                )
                                await asyncio.sleep(poll_sleep)"""
old_exc = """            except Exception as e:
                if not has_generated_text and chat and chat_backup:
                    chat.metadata = chat_backup["metadata"]
                    chat.cid = chat_backup["cid"]
                    chat.rid = chat_backup["rid"]
                    chat.rcid = chat_backup["rcid"]
                logger.debug(
                    "Stream parsing interrupted. Attempting to recover conversation context..."
                )"""
new_exc = """            except Exception as e:
                if not has_generated_text and chat and chat_backup:
                    chat.metadata = chat_backup["metadata"]
                    chat.cid = chat_backup["cid"]
                    chat.rid = chat_backup["rid"]
                    chat.rcid = chat_backup["rcid"]
                if getattr(self, "_active_streams", 1) <= 1:
                    await self.close()
                logger.debug(
                    "Stream parsing interrupted. Attempting to recover conversation context..."
                )"""
for a, b in ((old_loop, new_loop), (old_rec, new_rec), (old_sleep, new_sleep), (old_exc, new_exc)):
    if a not in s:
        sys.exit("unexpected gemini_webapi client.py source during AGX_STREAM_DROP_RECOVERY patch")
    s = s.replace(a, b, 1)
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
