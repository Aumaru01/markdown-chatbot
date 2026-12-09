from pathlib import Path

import numpy as np


class Embedder:
    """Local sentence-transformers model loaded from a path on disk."""

    def __init__(self, cfg: dict):
        from sentence_transformers import SentenceTransformer

        path = cfg["model_path"]
        if not Path(path).exists():
            raise FileNotFoundError(
                f"ไม่พบ embedding model ที่ path: {path} (ตั้งค่าใน config.yaml -> embedding.model_path)"
            )
        self.model = SentenceTransformer(path, device=cfg.get("device", "cpu"))
        self.batch_size = cfg.get("batch_size", 16)
        self.query_prefix = cfg.get("query_prefix", "") or ""
        self.doc_prefix = cfg.get("doc_prefix", "") or ""

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            [self.doc_prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        vec = self.model.encode(
            [self.query_prefix + text], normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vec[0], dtype=np.float32)
