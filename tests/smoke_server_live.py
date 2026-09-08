"""Live smoke test for the OpenAI-compatible server (real upstream VLM).

Starts the FastAPI app in-process (uvicorn thread), renders the first page of
``test_files/1.pdf``, and calls the API for the ``-doc`` and ``-table`` model
aliases. Requires a reachable upstream (default ``OPENAI_API_BASE``) and,
for full two-stage doc mode, the ``[layout]`` extra.

    python tests/smoke_server_live.py [port]
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import httpx
import uvicorn

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PDF = REPO_ROOT / "test_files" / "1.pdf"


def main(port: int = 8110) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from docmore.paddleocr_vl.server.app import create_app

    app = create_app()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    threading.Thread(target=server.run, daemon=True).start()

    base = f"http://127.0.0.1:{port}"
    for _ in range(200):
        try:
            response = httpx.get(f"{base}/health", timeout=2)
            if response.status_code == 200:
                print("health:", response.json())
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    else:
        raise SystemExit("server did not become healthy")

    models = httpx.get(f"{base}/v1/models", timeout=5).json()
    print("models:", [item["id"] for item in models["data"]])

    from docmore_utility import pdf_to_images, pil_to_base64

    page = pdf_to_images(SAMPLE_PDF, pages=[0], return_pil=True)[0]
    data_uri = pil_to_base64(page, format="PNG", with_data_uri=True)

    for model in ("paddleocr-vl-1.6-doc", "paddleocr-vl-1.6-table"):
        print(f"\n=== {model} ===")
        response = httpx.post(
            f"{base}/v1/chat/completions",
            json={
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_uri}}
                        ],
                    }
                ],
            },
            timeout=600.0,
        )
        print("status:", response.status_code)
        payload = response.json()
        if response.status_code != 200:
            print(payload)
            continue
        content = payload["choices"][0]["message"]["content"]
        print("usage:", payload["usage"])
        print("docmore:", {k: v for k, v in payload["docmore"].items() if k != "blocks"})
        print("markdown (first 400 chars):")
        print(content[:400])

    server.should_exit = True
    thread.join(timeout=10)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8110)
