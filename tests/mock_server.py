"""A minimal OpenAI-compatible mock of the PaddleOCR-VL VLM endpoint.

Serves ``POST /v1/chat/completions`` and inspects the user prompt to decide
which canned PaddleOCR-VL-style response to return:

* ``Table Recognition:``   -> OTSL stream
* ``Formula Recognition:`` -> LaTeX
* ``Chart Recognition:``   -> chart caption text
* ``Seal Recognition:``     -> seal text
* ``Spotting:``            -> spotting text
* default (``OCR:``)       -> plain text

Used by :mod:`tests.test_pipeline` to exercise the full pipeline without a
GPU, ONNX runtime, or the real PaddleOCR-VL server.

Run standalone::

    python tests/mock_server.py 18999
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TABLE_RESPONSE = (
    "<fcel>Name<fcel>Age<nl>"
    "<fcel>Alice<fcel>30<nl>"
    "<fcel>Bob<fcel>25<nl>"
)
FORMULA_RESPONSE = r"\( \sum_{i=1}^{n} x_i \geq \alpha \)"
CHART_RESPONSE = "A bar chart showing quarterly revenue growth."
SEAL_RESPONSE = "Official seal: Acme Corp."
SPOTTING_RESPONSE = "keyword hits: alpha, beta"
TEXT_RESPONSE = "The measured value is $E=mc^2$ for a mass of $m=3$ kg."

# (prompt substring, response) - first match wins.
_RULES: list[tuple[str, str]] = [
    ("Table Recognition:", TABLE_RESPONSE),
    ("Formula Recognition:", FORMULA_RESPONSE),
    ("Chart Recognition:", CHART_RESPONSE),
    ("Seal Recognition:", SEAL_RESPONSE),
    ("Spotting:", SPOTTING_RESPONSE),
]


def response_for(prompt: str) -> str:
    """Pick the canned response whose trigger phrase appears in the prompt."""
    for needle, response in _RULES:
        if needle in prompt:
            return response
    return TEXT_RESPONSE


def extract_user_text(body: dict) -> str:
    """Pull the text part out of an OpenAI chat-completion request body."""
    for message in body.get("messages", []):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        for part in content or []:
            if part.get("type") == "text":
                return part.get("text", "")
    return ""


class MockHandler(BaseHTTPRequestHandler):
    """Serve the mock chat-completions API."""

    def log_message(self, *args):  # noqa: D102 - silence stderr access logs
        pass

    def _send_json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802 - http.server API
        if self.path in ("/v1/models", "/models"):
            self._send_json(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "PaddleOCR-VL-1.6-GGUF.gguf",
                            "object": "model",
                            "owned_by": "mock",
                        }
                    ],
                }
            )
        else:
            self._send_json({"error": "not found"}, status=404)

    def do_POST(self):  # noqa: N802 - http.server API
        if "chat/completions" not in self.path:
            self._send_json({"error": "not found"}, status=404)
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        reply = response_for(extract_user_text(body))
        self._send_json(
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 0,
                "model": "PaddleOCR-VL-1.6-GGUF.gguf",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": max(1, len(reply) // 4),
                    "total_tokens": 10 + max(1, len(reply) // 4),
                },
            }
        )


def start_server(port: int = 0) -> tuple[ThreadingHTTPServer, int]:
    """Start the mock server on ``port`` (0 = auto-assign a free port).

    Returns:
        ``(server, bound_port)`` -- call ``server.serve_forever()`` in a thread
        (or ``server.shutdown()`` to stop).
    """
    server = ThreadingHTTPServer(("127.0.0.1", port), MockHandler)
    return server, server.server_address[1]


if __name__ == "__main__":
    listen_port = int(sys.argv[1]) if len(sys.argv) > 1 else 18999
    httpd, bound = start_server(listen_port)
    print(f"mock paddleocr-vl endpoint on http://127.0.0.1:{bound}/v1", flush=True)
    httpd.serve_forever()
