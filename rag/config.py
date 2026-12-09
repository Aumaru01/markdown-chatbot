import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | None = None) -> dict:
    path = Path(path or os.environ.get("RAG_CONFIG", ROOT / "config.yaml"))
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # relative storage paths are resolved from the project root
    for key in ("docs_dir", "index_dir"):
        p = Path(cfg["storage"][key])
        if not p.is_absolute():
            cfg["storage"][key] = str(ROOT / p)
    lc = cfg.get("logging") or {}
    if lc.get("dir") and not Path(lc["dir"]).is_absolute():
        lc["dir"] = str(ROOT / lc["dir"])
    return cfg
