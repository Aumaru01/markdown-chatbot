"""Start backend (REST API + vllm.LLM + RAG) and frontend (Gradio) in one command.

  python app.py                    # backend at backend.port + frontend at frontend.port
  python app.py --only backend     # = python backend.py
  python app.py --only frontend    # = python frontend.py (backend must already be running)
"""
import argparse
import logging
import threading
import time

import backend
import frontend
from rag.config import load_config
from rag.logging_setup import setup_logging

log = logging.getLogger("app")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["backend", "frontend"])
    p.add_argument("--config")
    a = p.parse_args()

    cfg = load_config(a.config)
    setup_logging(cfg)

    if a.only == "frontend":
        frontend.launch(cfg)
        return

    server = backend.make_server(cfg, backend.load_service(cfg))
    if a.only == "backend":
        server.run()
        return

    # backend in a background thread, frontend (blocking) in the main thread
    thread = threading.Thread(target=server.run, name="backend", daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            raise SystemExit("backend start ไม่สำเร็จ (port ถูกใช้อยู่หรือเปล่า?) ดู log ด้านบน")
        time.sleep(0.2)
    log.info("backend ready at http://%s:%s (API docs: /docs)", cfg["backend"]["host"], cfg["backend"]["port"])
    try:
        frontend.launch(cfg)
    finally:
        server.should_exit = True
        thread.join(timeout=10)


if __name__ == "__main__":
    main()
