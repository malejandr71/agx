"""Exercise the ACP client against a loopback gateway with slow response headers."""

import http.server
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "google-provider"))
import agx_acp


class SlowHeadersHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        time.sleep(0.35)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            self.wfile.write(
                b'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
                b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                b'data: [DONE]\n\n'
            )
        except (BrokenPipeError, ConnectionResetError):
            pass


class GatewayResponseDeadlineTests(unittest.TestCase):
    def test_slow_initial_headers_can_outlast_the_stream_socket_timeout(self):
        with http.server.HTTPServer(("127.0.0.1", 0), SlowHeadersHandler) as gateway:
            worker = threading.Thread(target=gateway.serve_forever)
            worker.start()
            account = {"gateway_port": gateway.server_port, "t3_label": "test gateway"}
            turn = agx_acp.Turn(None)
            try:
                with (
                    mock.patch.object(agx_acp, "read_gateway_api_key", return_value="test"),
                    mock.patch.object(agx_acp, "_wait_for_ip_pacing"),
                    mock.patch.object(agx_acp, "update"),
                    mock.patch.object(agx_acp, "GATEWAY_RESPONSE_HEADER_TIMEOUT_SEC", 2.0),
                ):
                    stop_reason, text, calls, _ = agx_acp.Agent._call_gateway_stream(
                        None,
                        "test-session",
                        [{"role": "user", "content": "test"}],
                        "gemini-4-neon",
                        "high",
                        turn,
                        account=account,
                        socket_timeout=0.1,
                    )
                self.assertEqual((stop_reason, text, calls), ("end_turn", "ok", []))
                self.assertEqual(turn.stream_socket.gettimeout(), 0.1)
            finally:
                if turn.connection is not None:
                    turn.connection.close()
                gateway.shutdown()
                worker.join()
