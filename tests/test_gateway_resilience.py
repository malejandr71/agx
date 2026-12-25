"""Resilience tests for the AGX Gemini Web backend, the slot gateway and the account router."""
from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

AGX = Path("/home/okaab/.local/opt/agx")
for _p in (AGX / "src", AGX / "google-provider"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import agx_router as ar  # noqa: E402
import webapi_backend as wb  # noqa: E402


# --------------------------------------------------------------------------- backend
class FakeClient:
    def __init__(self, gen: int) -> None:
        self.gen = gen
        self.closed = False
        self._quotas: dict = {}

    async def close(self) -> None:
        self.closed = True

    async def _fetch_quota(self) -> None:
        await asyncio.sleep(30)  # a hung quota request


def _out(text: str = "hi") -> dict:
    return {"text": text, "thoughts": [], "conversationId": "c", "requestId": "r", "responseId": "rc"}


class BackendTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.backend = wb.WebApiBackend(self.tmp.name)
        self.clients: list[FakeClient] = []
        b = self.backend

        async def ensure() -> FakeClient:
            if b._client is None:
                b._client_generation += 1
                b._client = FakeClient(b._client_generation)
                self.clients.append(b._client)
            return b._client

        b._ensure_client = ensure
        fast = {
            "_FIRST_BYTE_SECONDS": 0.3,
            "_INTER_CHUNK_SECONDS": 0.3,
            "_POLL_SECONDS": 0.05,
            "_RETRY_BACKOFF_SECONDS": 0.01,
            "_PRE_OUTPUT_BUDGET_SECONDS": 5.0,
            "_MAX_TURN_SECONDS": 10.0,
        }
        for name, value in fast.items():
            patcher = mock.patch.object(wb, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self) -> None:
        self.backend._loop.call_soon_threadsafe(self.backend._loop.stop)
        self.tmp.cleanup()

    def call(self, coro, timeout: float = 5.0):
        return asyncio.run_coroutine_threadsafe(coro, self.backend._loop).result(timeout)


class FirstByteAndEvictionTests(BackendTestCase):
    def test_defaults_match_the_spec(self) -> None:
        self.assertEqual(wb._LEVEL_PASSTHROUGH in (True, False), True)
        src = (AGX / "src" / "webapi_backend.py").read_text(encoding="utf-8")
        self.assertIn('"AGX_FIRST_BYTE_SECONDS", "145"', src)
        self.assertIn('"AGX_KEEPALIVE_SECONDS", "5"', src)
        self.assertIn("max_attempts", wb.WebApiBackend.stream_turn.__code__.co_varnames)

    def test_first_byte_timeout_retries_once_on_a_fresh_client(self) -> None:
        calls: list[str] = []

        async def run(prompt, model_id, effort, conversation, tracked, cancel_event):
            calls.append(model_id)
            if len(calls) == 1:
                await asyncio.sleep(30)  # Gemini never sends a first byte
            tracked({"text": "hi"}, {})
            return _out()

        self.backend._run = run
        t0 = time.monotonic()
        result = self.backend.stream_turn("p", model_id="neon-id", effort="high", max_attempts=2)
        self.assertTrue(result["ok"], result)
        self.assertLess(time.monotonic() - t0, 3.0)
        self.assertEqual(calls, ["neon-id", "neon-id"])  # same model on the retry
        self.assertEqual(len(self.clients), 2)
        self.assertTrue(self.clients[0].closed)
        self.assertFalse(self.clients[1].closed)
        self.assertEqual(self.backend._client_generation, 2)

    def test_router_single_attempt_fails_fast_with_503(self) -> None:
        calls: list[str] = []

        async def run(prompt, model_id, effort, conversation, tracked, cancel_event):
            calls.append(model_id)
            await asyncio.sleep(30)

        self.backend._run = run
        t0 = time.monotonic()
        result = self.backend.stream_turn("p", model_id="neon-id", max_attempts=1)
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertFalse(result["ok"])
        self.assertEqual(result["http_status"], "503")
        self.assertEqual(result["channel"], "webapi")
        self.assertIn("sent nothing", result["stderr_text"])
        self.assertEqual(len(calls), 1)

    def test_silent_turn_does_not_spend_quota_on_a_retry_without_time_to_answer(self) -> None:
        calls = []

        async def run(prompt, model_id, effort, conversation, tracked, cancel_event):
            calls.append(model_id)
            if len(calls) == 1:
                await asyncio.sleep(30)
            tracked({"text": "unexpected retry"}, {})
            return _out("unexpected retry")

        self.backend._run = run
        with (
            mock.patch.object(wb, "_FIRST_BYTE_SECONDS", 1.0),
            mock.patch.object(wb, "_PRE_OUTPUT_BUDGET_SECONDS", 1.7),
        ):
            result = self.backend.stream_turn("p", model_id="neon-id", max_attempts=2)
        self.assertFalse(result["ok"])
        self.assertEqual(calls, ["neon-id"])

    def test_stall_after_output_is_not_retried(self) -> None:
        calls: list[str] = []

        async def run(prompt, model_id, effort, conversation, tracked, cancel_event):
            calls.append(model_id)
            tracked({"thoughts": "thinking"}, {})
            await asyncio.sleep(30)

        self.backend._run = run
        result = self.backend.stream_turn("p", model_id="m", max_attempts=2)
        self.assertFalse(result["ok"])
        self.assertIn("stopped sending", result["stderr_text"])
        self.assertEqual(len(calls), 1)

    def test_transport_error_evicts_client_and_retries(self) -> None:
        calls: list[str] = []

        async def run(prompt, model_id, effort, conversation, tracked, cancel_event):
            calls.append(model_id)
            if len(calls) == 1:
                raise RuntimeError("curl: (35) OpenSSL SSL_ERROR_SYSCALL")
            tracked({"text": "ok"}, {})
            return _out("ok")

        self.backend._run = run
        result = self.backend.stream_turn("p", model_id="m")
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(calls), 2)
        self.assertTrue(self.clients[0].closed)

    def test_router_single_attempt_retries_instant_tls_handshake_once(self) -> None:
        calls: list[str] = []

        async def run(prompt, model_id, effort, conversation, tracked, cancel_event):
            calls.append(model_id)
            if len(calls) == 1:
                raise RuntimeError("curl: (35) OpenSSL SSL_ERROR_SYSCALL")
            tracked({"text": "recovered"}, {})
            return _out("recovered")

        self.backend._run = run
        result = self.backend.stream_turn("p", model_id="m", max_attempts=1)
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(calls), 2)
        self.assertTrue(self.clients[0].closed)

    def test_gemini_webapi_patches_present(self) -> None:
        import inspect
        import gemini_webapi.client as wc
        import gemini_webapi.utils.decorators as wd

        self.assertIn("impersonate=client.impersonate", inspect.getsource(wd))
        self.assertIn("AGX_STREAM_DROP_RECOVERY", inspect.getsource(wc))
        self.assertGreaterEqual(ar.UPSTREAM_READ_SECONDS, 480)
        self.assertGreaterEqual(ar.MAX_ATTEMPTS, 4)

    def test_stale_failure_does_not_close_newer_client(self) -> None:
        old = self.call(self.backend._ensure_client())
        self.assertEqual(old.gen, 1)
        self.backend._client = None  # a retry already replaced it
        new = self.call(self.backend._ensure_client())
        self.assertEqual(new.gen, 2)
        self.assertFalse(self.call(self.backend._evict_client(1)))
        self.assertIs(self.backend._client, new)
        self.assertFalse(new.closed)
        self.backend.impersonation = "chrome"
        self.assertTrue(self.call(self.backend._evict_client(2)))
        self.assertIsNone(self.backend._client)
        self.assertTrue(new.closed)
        self.assertEqual(self.backend._client_cookie_mtime, 0.0)
        self.assertEqual(self.backend.impersonation, "")


class KeepaliveTests(BackendTestCase):
    """The router here closes connections idle for ~14 s, so a silent turn must keep traffic flowing."""

    def _turn(self, get) -> dict:
        class Session:
            pass

        class Chat:
            cid = rid = rcid = "x"

            def __init__(self, client, model=None) -> None:
                pass

            async def send_message_stream(self, prompt, **kwargs):
                await asyncio.sleep(0.2)  # the model thinks without sending anything
                yield mock.Mock(text="done", thoughts="")

        session = Session()
        session.get = get
        client = FakeClient(1)
        client.client = session
        self.backend._client = client
        with mock.patch.object(wb, "ChatSession", Chat), mock.patch.object(wb, "_KEEPALIVE_SECONDS", 0.03):
            out = self.call(self.backend._run_turn("p", "m", None, None, None, None))
            time.sleep(0.05)
            return out

    def test_silent_turn_sends_keepalive_traffic_and_stops_after(self) -> None:
        calls: list[str] = []

        async def get(url, timeout=None):
            calls.append(url)

        self.assertEqual(self._turn(get)["text"], "done")
        self.assertGreaterEqual(len(calls), 3)
        seen = len(calls)
        time.sleep(0.1)
        self.assertEqual(len(calls), seen)

    def test_keepalive_failure_does_not_fail_the_turn(self) -> None:
        async def get(url, timeout=None):
            raise ConnectionError("reset")

        self.assertEqual(self._turn(get)["text"], "done")


class QuotaTests(BackendTestCase):
    def test_hanging_quota_fetch_never_blocks_more_than_3s(self) -> None:
        self.call(self.backend._ensure_client())
        t0 = time.monotonic()
        self.assertIsNone(self.backend.pro_quota_error())
        self.assertLess(time.monotonic() - t0, 3.5)
        t1 = time.monotonic()
        self.assertIsNone(self.backend.pro_quota_error())
        self.assertLess(time.monotonic() - t1, 0.5)

    def test_cached_exhausted_quota_answers_immediately(self) -> None:
        self.backend._quota_cache = (
            time.monotonic(),
            {"pro": {"action_id": 4, "usage_percentage": 100, "reset_time": time.time() + 3600}},
        )
        t0 = time.monotonic()
        result = self.backend.pro_quota_error()
        self.assertLess(time.monotonic() - t0, 0.2)
        self.assertIsNotNone(result)
        self.assertEqual(result["http_status"], "429")
        self.assertTrue(result["quota_exhausted"])


# ---------------------------------------------------------------------------- router
class FakeResp:
    def __init__(self, status: int, chunks=(b"ok",), headers=(), raise_after: bool = False) -> None:
        self.status = status
        self.chunks = list(chunks)
        self.headers = list(headers) or [("Content-Type", "text/event-stream")]
        self.raise_after = raise_after
        self.closed = False

    def getheaders(self):
        return list(self.headers)

    def read(self, amt=None) -> bytes:
        data, self.chunks = b"".join(self.chunks), []
        return data

    def read1(self, amt: int) -> bytes:
        if self.chunks:
            return self.chunks.pop(0)
        if self.raise_after:
            raise ConnectionResetError("upstream dropped")
        return b""

    def close(self) -> None:
        self.closed = True


class FakeDownstream(ar.Downstream):
    def __init__(self) -> None:
        self.status = None
        self.headers: list = []
        self.chunks: list[bytes] = []

    def start(self, status, headers) -> None:
        self.status = status
        self.headers = list(headers)

    def write(self, data: bytes) -> None:
        self.chunks.append(data)

    @property
    def data(self) -> bytes:
        return b"".join(self.chunks)


def _auto(n: int) -> dict:
    return {"id": f"a{n}", "title": "Auto", "mode_category": ar.TIER_FLASH}


def _full(n: int) -> list[dict]:
    return [
        _auto(n),
        {"id": f"h{n}", "title": "Helium", "mode_category": ar.TIER_FAST},
        {"id": f"n{n}", "title": "Neon", "mode_category": ar.TIER_PRO},
    ]


class RouterTestCase(unittest.TestCase):
    SLOTS = {1: (18080, False), 2: (18081, False), 6: (18085, True), 7: (18086, True)}

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        accounts = []
        self.homes: dict[int, Path] = {}
        self.now = [1000.0]
        self.calls: list[dict] = []
        for slot, (port, full) in self.SLOTS.items():
            home = root / f"slot{slot}"
            home.mkdir()
            self.homes[slot] = home
            (home / "gateway_config.json").write_text(json.dumps({"keys": [f"key-{slot}"], "project": "agx-local"}))
            self.write_state(slot, True, _full(slot) if full else [_auto(slot)])
            accounts.append({"slot": slot, "gateway_port": port, "agx_home": str(home), "email": f"user{slot}@example.com"})
        (root / "accounts.json").write_text(json.dumps({"version": 1, "accounts": accounts}))
        self.responses: dict[int, list] = {}

        def opener(slot, method, path, headers, body, *, response_timeout=None):
            self.calls.append({"port": slot.port, "path": path, "headers": dict(headers), "body": body,
                               "response_timeout": response_timeout})
            queue = self.responses.get(slot.port) or [lambda: FakeResp(200, [b"ok"])]
            item = queue.pop(0) if len(queue) > 1 else queue[0]
            if isinstance(item, BaseException):
                raise item
            return item()

        self.state_dir = root / "router"
        self.router = ar.Router(root / "accounts.json", self.state_dir, clock=lambda: self.now[0], opener=opener)
        self.router.ensure_config()
        self.router.reload(force=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write_state(self, slot: int, logged_in: bool, models: list[dict]) -> None:
        path = self.homes[slot] / "session_state.json"
        path.write_text(json.dumps({"logged_in": logged_in, "email": f"user{slot}@example.com", "available_models": models}))
        bumped = time.time() + len(self.calls) + self.now[0]
        os.utime(path, (bumped, bumped))

    def forward(self, model: str = "gemini-4-neon", conv: str | None = None, body: bytes | None = None):
        body = body or json.dumps({"contents": [{"role": "user", "parts": [{"text": "hello router"}]}]}).encode()
        headers = [("Content-Type", "application/json"), ("x-goog-api-key", "client-key")]
        if conv:
            headers.append(("x-agx-conversation-id", conv))
        ds = FakeDownstream()
        path = f"/v1/projects/p/locations/global/publishers/google/models/{model}:streamGenerateContent?alt=sse"
        status = self.router.forward("POST", path, headers, body, ds)
        return status, ds, body

    @staticmethod
    def body_for(i: int) -> bytes:
        return json.dumps({"contents": [{"role": "user", "parts": [{"text": f"question {i}"}]}]}).encode()


class RouterTierTests(RouterTestCase):
    def test_tier_names(self) -> None:
        self.assertEqual(ar.tier_for_name("gemini-4-neon"), ar.TIER_PRO)
        self.assertEqual(ar.tier_for_name("gemini-4-hydrogen"), ar.TIER_FAST)
        self.assertEqual(ar.tier_for_name("gemini-helium"), ar.TIER_FAST)
        self.assertEqual(ar.tier_for_name("gemini-3.6-flash"), ar.TIER_FLASH)

    def test_neon_and_helium_never_reach_auto_only_slots(self) -> None:
        for i in range(12):
            for model in ("gemini-4-neon", "gemini-4-hydrogen", "gemini-helium"):
                status, _, _ = self.forward(model, body=self.body_for(i))
                self.assertEqual(status, 200)
        self.assertEqual({c["port"] for c in self.calls}, {18085, 18086})

    def test_neon_uses_remaining_quota_and_keeps_model_on_exhaustion(self) -> None:
        self.router.slots[6].pro_quota = (self.now[0], 19, 0)
        self.router.slots[7].pro_quota = (self.now[0], 39000, 0)
        self.assertEqual(self.router.choose(ar.TIER_PRO).slot_id, 7)
        self.router.slots[6].pro_quota = (self.now[0], 0, 0)
        self.router.slots[7].pro_quota = (self.now[0], 0, 0)
        status, ds, _ = self.forward()
        self.assertEqual(status, 429)
        self.assertIn(b"NEON_QUOTA_EXHAUSTED", ds.data)
        self.assertEqual(self.calls, [])

    def test_generic_rate_limit_is_returned_without_changing_slots(self) -> None:
        self.responses[18085] = [lambda: FakeResp(429, [b'{"error":{"code":"verification_required"}}'])]
        status, _, _ = self.forward()
        self.assertEqual(status, 429)
        self.assertEqual([c["port"] for c in self.calls], [18085])

    def test_catalog_uses_a_slot_with_neon_and_allowlist_filters_accounts(self) -> None:
        ds = FakeDownstream()
        self.router.forward("GET", "/v1/models", [], b"", ds)
        self.assertEqual(self.calls[-1]["port"], 18085)
        self.router.allowed_slots = {6, 7}
        self.router.reload(force=True)
        self.assertEqual(set(self.router.slots), {6, 7})

    def test_auto_spreads_across_all_signed_in_slots(self) -> None:
        for i in range(8):
            self.forward("gemini-3.6-flash", body=self.body_for(i))
        self.assertEqual({c["port"] for c in self.calls}, {18080, 18081, 18085, 18086})

    def test_neon_without_eligible_slot_is_503_and_skips_auto_slots(self) -> None:
        for slot in (6, 7):
            for _ in range(2):
                self.router.record_failure(self.router.slots[slot], status=503)
        status, ds, _ = self.forward("gemini-4-neon")
        self.assertEqual(status, 503)
        self.assertEqual(ds.status, 503)
        self.assertEqual(self.calls, [])

    def test_conversation_affinity_pins_slot(self) -> None:
        ports = {self.forward("gemini-3.6-flash", body=self.body_for(42)) and self.calls[-1]["port"] for _ in range(5)}
        self.assertEqual(len(ports), 1)

    def test_opaque_model_id_is_mapped_to_target_slot(self) -> None:
        for _ in range(2):
            self.router.record_failure(self.router.slots[6], status=503)
        status, _, _ = self.forward("n6")
        self.assertEqual(status, 200)
        self.assertEqual(self.calls[-1]["port"], 18086)
        self.assertIn("/models/n7:", self.calls[-1]["path"])

    def test_router_picks_up_a_key_rotated_on_disk(self) -> None:
        path = self.state_dir / "gateway_config.json"
        cfg = json.loads(path.read_text(encoding="utf-8"))
        old = self.router.api_keys[0]
        cfg["keys"] = [{"key": "rotated", "enabled": True}]
        path.write_text(json.dumps(cfg), encoding="utf-8")
        self.router.reload(force=True)
        self.assertTrue(self.router.authorized([("Authorization", "Bearer rotated")], "/v1/models"))
        self.assertFalse(self.router.authorized([("Authorization", f"Bearer {old}")], "/v1/models"))

    def test_router_key_validation(self) -> None:
        key = self.router.api_keys[0]
        self.assertTrue(self.router.authorized([("x-goog-api-key", key)], "/v1/x"))
        self.assertTrue(self.router.authorized([("Authorization", f"Bearer {key}")], "/v1/x"))
        self.assertTrue(self.router.authorized([], f"/v1/x?key={key}"))
        self.assertFalse(self.router.authorized([("x-goog-api-key", "nope")], "/v1/x"))
        self.assertFalse(self.router.authorized([], "/v1/x"))


class RouterCircuitTests(RouterTestCase):
    def test_two_failures_open_circuit_for_120s(self) -> None:
        slot = self.router.slots[6]
        self.router.record_failure(slot, status=503)
        self.assertTrue(slot.healthy(self.now[0]))
        self.router.record_failure(slot, reason="transport: ConnectionResetError")
        self.assertFalse(slot.healthy(self.now[0]))
        self.now[0] += 119
        self.assertFalse(slot.healthy(self.now[0]))
        self.now[0] += 2
        self.assertTrue(slot.healthy(self.now[0]))
        self.router.record_success(slot)
        self.assertEqual(slot.failures, 0)

    def test_401_needs_reauth_and_429_cools_down(self) -> None:
        s7 = self.router.slots[7]
        self.router.record_failure(s7, status=401)
        self.now[0] += 1000
        self.assertFalse(s7.healthy(self.now[0]))
        self.write_state(7, True, _full(7))  # signed in again
        self.router.reload(force=True)
        self.assertTrue(self.router.slots[7].healthy(self.now[0]))
        s6 = self.router.slots[6]
        self.router.record_failure(s6, status=429, retry_after=30)
        self.assertFalse(s6.healthy(self.now[0]))
        self.now[0] += 31
        self.assertTrue(s6.healthy(self.now[0]))


class RouterFailoverTests(RouterTestCase):
    def test_slow_neon_failure_does_not_restart_the_full_wait_on_another_slot(self) -> None:
        def exhausted_attempt():
            self.now[0] += 148.0
            return FakeResp(504, [b'{"error":{"code":"DEADLINE_EXCEEDED"}}'])

        self.responses[18085] = [exhausted_attempt]
        status, ds, _ = self.forward("gemini-4-neon")
        self.assertEqual(status, 504)
        self.assertIn(b"DEADLINE_EXCEEDED", ds.data)
        self.assertEqual([call["port"] for call in self.calls], [18085])

    def test_neon_failover_gets_only_the_unused_header_time(self) -> None:
        def fast_failure():
            self.now[0] += 10.0
            return FakeResp(503)

        self.responses[18085] = [fast_failure]
        status, _, _ = self.forward("gemini-4-neon")
        self.assertEqual(status, 200)
        self.assertEqual([call["response_timeout"] for call in self.calls], [150.0, 140.0])

    def test_pre_output_failure_fails_over_once_with_full_body_and_no_foreign_conversation(self) -> None:
        self.router.conv_owner["conv-abc"] = 6
        self.responses[18085] = [lambda: FakeResp(503, [b'{"error": {}}'])]
        self.responses[18086] = [lambda: FakeResp(200, [b"data: one\n\n", b"data: two\n\n"])]
        status, ds, body = self.forward("gemini-4-neon", conv="conv-abc")
        self.assertEqual(status, 200)
        self.assertEqual([c["port"] for c in self.calls], [18085, 18086])
        first, second = self.calls
        self.assertEqual(first["headers"].get("x-agx-conversation-id"), "conv-abc")
        self.assertNotIn("x-agx-conversation-id", {k.lower() for k in second["headers"]})
        self.assertEqual(second["body"], body)
        for call, slot in ((first, 6), (second, 7)):
            self.assertEqual(call["headers"]["X-AGX-Router-Single-Attempt"], "1")
            self.assertEqual(call["headers"]["x-goog-api-key"], f"key-{slot}")
            self.assertEqual(call["headers"]["Authorization"], f"Bearer key-{slot}")
            self.assertIn("/models/gemini-4-neon:", call["path"])
        self.assertEqual(ds.data, b"data: one\n\ndata: two\n\n")
        self.assertEqual(self.router.slots[6].failures, 1)

    def test_failover_tries_up_to_max_attempts_slots(self) -> None:
        for port in (18080, 18081, 18085, 18086):
            self.responses[port] = [lambda: FakeResp(503, [b'{"error": {}}'])]
        status, ds, _ = self.forward("gemini-3.6-flash")
        self.assertEqual(status, 503)
        self.assertEqual(ds.status, 503)
        self.assertEqual(len(self.calls), ar.MAX_ATTEMPTS)
        self.assertEqual(len({c["port"] for c in self.calls}), ar.MAX_ATTEMPTS)

    def test_transport_error_fails_over(self) -> None:
        self.responses[18085] = [ConnectionRefusedError("down")]
        status, ds, _ = self.forward("gemini-4-neon")
        self.assertEqual(status, 200)
        self.assertEqual([c["port"] for c in self.calls], [18085, 18086])

    def test_no_failover_after_bytes_streamed(self) -> None:
        self.responses[18085] = [lambda: FakeResp(200, [b"data: partial\n\n"], raise_after=True)]
        status, ds, _ = self.forward("gemini-4-neon")
        self.assertEqual(status, 200)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(ds.data, b"data: partial\n\n")
        self.assertEqual(self.router.slots[6].failures, 1)


class RouterCatalogTests(RouterTestCase):
    def test_union_catalog_sync_without_emails(self) -> None:
        path = self.state_dir / "session_state.json"
        state = json.loads(path.read_text())
        self.assertTrue(state["logged_in"])
        self.assertEqual(
            sorted(r["mode_category"] for r in state["available_models"]),
            sorted([ar.TIER_FLASH, ar.TIER_FAST, ar.TIER_PRO]),
        )
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        cfg = self.state_dir / "gateway_config.json"
        self.assertEqual(stat.S_IMODE(cfg.stat().st_mode), 0o600)
        self.assertTrue(json.loads(cfg.read_text())["keys"])
        self.assertNotIn("@", path.read_text() + json.dumps(self.router.health()))

        for port in (18080, 18081, 18085, 18086):
            self.responses[port] = [lambda: FakeResp(503, [b'{"error": "user1@example.com"}'])]
        with self.assertLogs("agx-router", level="WARNING") as logs:
            self.forward("gemini-3.6-flash")
        self.assertFalse(any("@" in line for line in logs.output))
        for call in self.calls:
            self.assertFalse(any("@" in f"{k}{v}" for k, v in call["headers"].items()))

        for slot in (2, 6, 7):
            self.write_state(slot, False, [])
        self.router.reload(force=True)
        state = json.loads(path.read_text())
        self.assertTrue(state["logged_in"])
        self.assertEqual([r["mode_category"] for r in state["available_models"]], [ar.TIER_FLASH])

        self.write_state(1, False, [])
        self.router.reload(force=True)
        state = json.loads(path.read_text())
        self.assertFalse(state["logged_in"])
        self.assertEqual(state["available_models"], [])


# --------------------------------------------------------------------------- gateway
class GatewayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        os.environ["AGX_HOME"] = cls.tmp.name
        try:
            import vertex_gateway as vg
        except Exception as exc:  # noqa: BLE001
            raise unittest.SkipTest(f"vertex_gateway import failed: {type(exc).__name__}: {exc}")
        cls.vg = vg

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    @staticmethod
    def _text(err: Exception) -> str:
        return " ".join(str(a) for a in err.args) + " " + str(getattr(err, "message", ""))

    def test_webapi_errors_are_labelled_gemini_web(self) -> None:
        failure = {"ok": False, "summary": {"errors": [{"code": "UNAVAILABLE", "message": "boom"}]}}
        web = self.vg.map_upstream_error_to_vertex({**failure, "channel": "webapi"})
        self.assertIn("Upstream Gemini Web error", self._text(web))
        bg3 = self.vg.map_upstream_error_to_vertex(failure)
        self.assertIn("Upstream BG3 error", self._text(bg3))

    def test_router_header_forces_single_attempt(self) -> None:
        seen: dict = {}

        class FakeBackend:
            def pro_quota_error(self):
                return None

            def stream_turn(self, prompt, **kw):
                seen.clear()
                seen.update(kw)
                return {"ok": True}

        with mock.patch.object(self.vg.webapi_backend, "backend_for", return_value=FakeBackend()):
            self.vg._REQUEST_CTX.single_attempt = True
            try:
                self.vg._upstream_stream_turn("p", {"available_models": []}, "", mode_id="m1", effort="high")
            finally:
                self.vg._REQUEST_CTX.single_attempt = False
            self.assertEqual(seen["max_attempts"], 1)
            self.assertEqual(seen["model_id"], "m1")
            self.assertEqual(seen["effort"], "high")
            self.vg._upstream_stream_turn("p", {"available_models": []}, "", mode_id="m1")
            self.assertEqual(seen["max_attempts"], 2)

    def test_continuation_prompt_forbids_generic_chat(self) -> None:
        body = {"contents": [{"role": "user", "parts": [{"text": "continue"}]}]}
        text = self.vg.continuation_prompt(body, 0, "<tool>", "</tool>", ["read_file"])
        self.assertIsNotNone(text)
        self.assertIn("How can I help you?", text)
        self.assertIn("not a new chat", text)


class GatewayOutputTests(unittest.TestCase):
    def test_webapi_owns_the_first_output_deadline(self) -> None:
        import vertex_gateway as vg

        handler = mock.Mock()
        handler.request_version = "HTTP/1.1"
        handler.server.upstream_timeout = 480
        handler._upstream_failed = vg.VertexGatewayRequestHandler._upstream_failed
        handler._prepare_compat_protocol_turn.return_value = {
            "stream": True, "canonical_model": "gemini-4-neon", "bg3_model": "test-model",
            "prompt": "test", "mode_id": None, "effort": "high", "transport": "webapi",
            "feature_mode": "", "conversation_id": "", "include_thoughts": True,
            "include_usage": False, "stop_sequences": [], "tool_nonce": "",
            "allowed_tool_names": [],
        }
        clock = SimpleNamespace(time=time.time, monotonic=mock.Mock(return_value=0.0))
        stream_done = mock.Mock()
        stream_done.wait.side_effect = [False, True]
        heartbeat = mock.Mock()
        threading_api = SimpleNamespace(
            Event=mock.Mock(side_effect=[threading.Event(), stream_done]),
            Lock=threading.Lock, Thread=heartbeat,
        )

        def late_but_valid_reply(_prompt, _state, _cookie, *, on_frame, cancel_event, **_):
            clock.monotonic.return_value = 124.0
            heartbeat.call_args.kwargs["target"]()
            self.assertFalse(cancel_event.is_set(), "gateway cancelled before the backend deadline")
            on_frame({"text": "ok"}, {})
            return {"ok": True, "channel": "webapi", "summary": {"text": "ok"}}

        with (
            mock.patch.object(vg, "threading", threading_api),
            mock.patch.object(vg, "time", clock),
            mock.patch.object(vg.webapi_backend, "uses_webapi", return_value=True),
            mock.patch.object(vg, "_upstream_stream_turn", side_effect=late_but_valid_reply),
        ):
            status = vg.VertexGatewayRequestHandler._handle_openai_chat_completions(
                handler, {}, {}, {}, "",
            )
        self.assertEqual(status, 200)
        self.assertTrue(any(b'"content":"ok"' in call.args[0]
                            for call in handler._write_http_chunk.call_args_list))

    def test_canned_output_is_withheld_and_mapped_to_unavailable(self) -> None:
        import vertex_gateway as vg

        failure = "I encountered an error doing what you asked. Could you try again?"
        observed = []

        def upstream(_prompt, _state, _cookie, **kwargs):
            for text in (failure[:14], failure):
                kwargs["on_frame"]({"text": text}, {})
            return {"ok": True, "channel": "webapi", "summary": {"text": failure}}

        with mock.patch.object(vg.webapi_backend, "backend_for", return_value=None), \
             mock.patch.object(vg.ga, "stream_gemini_turn", side_effect=upstream):
            result = vg._upstream_stream_turn("prompt", {}, "", on_frame=lambda frame, _: observed.append(frame["text"]))
        self.assertEqual(observed, ["", ""])
        self.assertFalse(result["ok"])
        self.assertEqual(result["summary"]["text"], "")
        self.assertEqual(vg.map_upstream_error_to_vertex(result).http_code, 503)

    def test_web_effort_does_not_map_extra_high_or_max_to_high(self) -> None:
        self.assertTrue(wb.supports_thinking_effort("high"))
        self.assertTrue(wb.supports_thinking_effort("auto"))
        self.assertFalse(wb.supports_thinking_effort("xhigh"))
        self.assertFalse(wb.supports_thinking_effort("max"))

    def test_default_impersonation_avoids_chrome145_resets(self) -> None:
        self.assertEqual(wb._IMPERSONATIONS[0], "chrome131")
        self.assertNotIn("chrome145", wb._IMPERSONATIONS)

    def test_webapi_backend_forwards_multimodal_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            backend = wb.WebApiBackend(tmp)
            seen_files: list[list[str] | None] = []

            async def ensure():
                if backend._client is None:
                    backend._client_generation += 1
                    backend._client = FakeClient(backend._client_generation)
                return backend._client

            async def run(prompt, model_id, effort, conversation, tracked, cancel_event, files=None):
                seen_files.append(files)
                tracked({"text": "red and green"}, {})
                return _out("red and green")

            backend._ensure_client = ensure
            backend._run = run
            try:
                res = backend.stream_turn("describe image", model_id="h6", files=["/tmp/a.png"])
                self.assertTrue(res["ok"], res)
                self.assertEqual(seen_files, [["/tmp/a.png"]])
            finally:
                backend._loop.call_soon_threadsafe(backend._loop.stop)

    def test_multimodal_extraction_vertex_openai_anthropic_and_cleanup(self) -> None:
        import base64
        import model_bridge as mb
        import vertex_gateway as vg

        png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32).decode("ascii")

        # 1. Vertex AI direct inlineData + nested functionResponse inlineData (current turn only)
        media: list[dict] = []
        v_body = {
            "contents": [
                {"role": "user", "parts": [{"text": "old"}, {"inlineData": {"mimeType": "image/png", "data": png_b64}}]},
                {"role": "model", "parts": [{"text": "seen old"}]},
                {
                    "role": "user",
                    "parts": [
                        {"text": "check these"},
                        {"inlineData": {"mimeType": "image/png", "data": png_b64}},
                        {
                            "functionResponse": {
                                "name": "read_file",
                                "response": {"inlineData": {"mimeType": "video/mp4", "data": png_b64}},
                            }
                        },
                    ],
                },
            ]
        }
        prompt = vg.vertex_contents_to_prompt(v_body, media=media)
        self.assertEqual(len(media), 2)
        self.assertEqual([m["mime"] for m in media], ["image/png", "video/mp4"])
        self.assertIn("uploaded with this message", prompt)
        self.assertNotIn("receives text only", prompt)

        # Materialization writes private temp files and cleans them up on exit.
        with mock.patch.object(vg.webapi_backend, "uses_webapi", return_value=True):
            with vg._materialize_media_files(media) as paths:
                self.assertEqual(len(paths), 2)
                for p in paths:
                    self.assertTrue(Path(p).is_file())
                    self.assertEqual(stat.S_IMODE(Path(p).stat().st_mode), 0o600)
                created = list(paths)
            for p in created:
                self.assertFalse(Path(p).exists())

        # 2. OpenAI chat completions image_url
        oa_plan = mb.compile_openai_chat_to_prompt({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what color?"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                    ],
                }
            ]
        })
        self.assertEqual(len(oa_plan["media_attachments"]), 1)
        self.assertEqual(oa_plan["media_attachments"][0]["mime"], "image/png")

        # 3. Anthropic messages image inside tool_result
        anth_plan = mb.compile_anthropic_messages_to_prompt({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": [
                                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": png_b64}}
                            ],
                        }
                    ],
                }
            ]
        })
        self.assertEqual(len(anth_plan["media_attachments"]), 1)
        self.assertEqual(anth_plan["media_attachments"][0]["mime"], "image/jpeg")


class RouterPerTierCircuitTests(RouterTestCase):
    def test_neon_503_circuit_does_not_block_helium_or_auto(self) -> None:
        self.responses[18085] = [lambda: FakeResp(503, [b'{"error": {}}'])]
        self.responses[18086] = [lambda: FakeResp(503, [b'{"error": {}}'])]
        # Two Neon 503 rounds trip the Neon circuit on slots 6 & 7.
        self.forward("gemini-4-neon", body=self.body_for(1))
        self.forward("gemini-4-neon", body=self.body_for(2))
        self.assertEqual(self.router.eligible(ar.TIER_PRO), [])
        # Helium and Auto stay completely healthy on slots 6 & 7!
        self.assertEqual([s.slot_id for s in self.router.eligible(ar.TIER_FAST)], [6, 7])
        self.responses[18085] = [lambda: FakeResp(200, [b"helium-ok"])]
        self.responses[18086] = [lambda: FakeResp(200, [b"helium-ok"])]
        status, ds, _ = self.forward("gemini-4-hydrogen", body=self.body_for(3))
        self.assertEqual(status, 200)
        self.assertEqual(ds.data, b"helium-ok")


if __name__ == "__main__":
    unittest.main()
