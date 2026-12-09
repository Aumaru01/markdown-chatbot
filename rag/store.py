"""Tiny persistent vector store (numpy + json). Good for hundreds of .md files."""
import json
import threading
from pathlib import Path

import numpy as np


class VectorStore:
    def __init__(self, index_dir: str):
        self.dir = Path(index_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.files: list[dict] = []          # one meta per file, aligned with file_emb
        self.file_emb: np.ndarray | None = None
        self.chunks: list[dict] = []         # {"file", "heading", "text"}, aligned with chunk_emb
        self.chunk_emb: np.ndarray | None = None
        self._load()

    # ---------- persistence ----------
    def _load(self):
        if not (self.dir / "files.json").exists():
            return
        self.files = json.loads((self.dir / "files.json").read_text("utf-8"))
        self.chunks = json.loads((self.dir / "chunks.json").read_text("utf-8"))
        if self.files:
            self.file_emb = np.load(self.dir / "file_emb.npy")
        if self.chunks:
            self.chunk_emb = np.load(self.dir / "chunk_emb.npy")

    def _save(self):
        (self.dir / "files.json").write_text(
            json.dumps(self.files, ensure_ascii=False, indent=1), "utf-8")
        (self.dir / "chunks.json").write_text(
            json.dumps(self.chunks, ensure_ascii=False), "utf-8")
        for name, arr in (("file_emb.npy", self.file_emb), ("chunk_emb.npy", self.chunk_emb)):
            p = self.dir / name
            if arr is not None and len(arr):
                np.save(p, arr)
            elif p.exists():
                p.unlink()

    # ---------- mutations ----------
    def _remove(self, name: str):
        keep_f = [i for i, f in enumerate(self.files) if f["name"] != name]
        if len(keep_f) != len(self.files):
            self.files = [self.files[i] for i in keep_f]
            self.file_emb = self.file_emb[keep_f] if keep_f else None
        keep_c = [i for i, c in enumerate(self.chunks) if c["file"] != name]
        if len(keep_c) != len(self.chunks):
            self.chunks = [self.chunks[i] for i in keep_c]
            self.chunk_emb = self.chunk_emb[keep_c] if keep_c else None

    def upsert_file(self, meta: dict, profile_vec: np.ndarray,
                    chunks: list[dict], chunk_vecs: np.ndarray):
        with self.lock:
            self._remove(meta["name"])
            self.files.append(meta)
            pv = profile_vec[None, :]
            self.file_emb = pv if self.file_emb is None else np.vstack([self.file_emb, pv])
            self.chunks.extend(chunks)
            self.chunk_emb = chunk_vecs if self.chunk_emb is None else np.vstack([self.chunk_emb, chunk_vecs])
            self._save()

    def remove_file(self, name: str):
        with self.lock:
            self._remove(name)
            self._save()

    def clear(self):
        with self.lock:
            self.files, self.chunks = [], []
            self.file_emb = self.chunk_emb = None
            self._save()

    # ---------- queries ----------
    @property
    def dim(self) -> int | None:
        return None if self.file_emb is None else int(self.file_emb.shape[1])

    def file_names(self) -> list[str]:
        return [f["name"] for f in self.files]

    def chunk_file_index(self) -> np.ndarray:
        pos = {f["name"]: i for i, f in enumerate(self.files)}
        return np.array([pos[c["file"]] for c in self.chunks], dtype=np.int64)
