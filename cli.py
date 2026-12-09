"""Command line usage.

  python cli.py ingest docs/*.md
  python cli.py ask "ขั้นตอน backup database ทำยังไง"
  python cli.py list
  python cli.py delete deploy_web_app.md
  python cli.py reindex
"""
import argparse
import glob
import json
import logging

from rag.config import load_config
from rag.logging_setup import setup_logging
from rag.pipeline import RAGService


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ingest"); s.add_argument("paths", nargs="+")
    s = sub.add_parser("ask"); s.add_argument("question"); s.add_argument("--debug", action="store_true")
    sub.add_parser("list")
    s = sub.add_parser("delete"); s.add_argument("name")
    sub.add_parser("reindex")
    a = p.parse_args()

    cfg = load_config(a.config)
    setup_logging(cfg, console_level="WARNING")  # quiet console, full log in logs/
    svc = RAGService(cfg)

    if a.cmd == "ingest":
        for pattern in a.paths:
            for path in glob.glob(pattern) or [pattern]:
                with open(path, "rb") as f:
                    r = svc.ingest(path, f.read())
                print(("OK  " if r["ok"] else "ERR ") + r["file"] + " - " + r["message"])
    elif a.cmd == "ask":
        r = svc.ask(a.question)
        print(r["answer"])
        if r["reason"]:
            print(f"(เหตุผล: {r['reason']})")
        if r["file"]:
            print(f"[อ้างอิง: {r['file']}]")
        if a.debug:
            print(json.dumps(r["debug"], ensure_ascii=False, indent=2))
    elif a.cmd == "list":
        for d in svc.list_docs():
            print(f"{d['name']:40} {d['n_chunks']:>4} chunks  {d['title']}")
    elif a.cmd == "delete":
        svc.delete(a.name); print("deleted", a.name)
    elif a.cmd == "reindex":
        print("reindexed", svc.reindex_all(), "files")


if __name__ == "__main__":
    main()
