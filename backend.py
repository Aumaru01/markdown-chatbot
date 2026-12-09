"""Backend: REST API (FastAPI) on top of RAGService + vllm.LLM loaded in this process.

  python backend.py          # backend only, at backend.host:backend.port
  python app.py              # backend + frontend together

Endpoints (interactive docs at http://<backend>/docs):
  GET    /health                 status, LLM loaded, number of documents
  GET    /documents              list documents
  POST   /documents              upload .md files (multipart field "files"; optional "name" = new name, 1 file only)
  DELETE /documents/{name}       delete a document
  POST   /reindex                rebuild the whole index
  POST   /ask                    {"question": str, "history": [{"role", "content"}]} -> answer
"""
import logging

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from rag.config import load_config
from rag.logging_setup import setup_logging
from rag.llm import make_llm
from rag.pipeline import RAGService

log = logging.getLogger(__name__)


class Message(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    question: str
    history: list[Message] = []


def load_service(cfg: dict) -> RAGService:
    # load the LLM (vllm.LLM -> rag.llm.MODEL_STATE) before the embedder,
    # so vLLM gets the GPU memory set in llm.gpu_memory_utilization
    make_llm(cfg["llm"]).load()
    return RAGService(cfg)  # reuses the loaded model


def create_api(service: RAGService) -> FastAPI:
    api = FastAPI(title="DevOps RAG Chatbot API")

    # sync handlers run in FastAPI's thread pool; LocalLLM serializes generation with a lock
    @api.get("/health")
    def health():
        return {"status": "ok", "llm_loaded": service.llm.loaded, "documents": len(service.list_docs())}

    @api.get("/documents")
    def list_documents():
        return service.list_docs()

    @api.post("/documents")
    def upload_documents(files: list[UploadFile] = File(...), name: str | None = Form(None)):
        if name and name.strip() and len(files) > 1:
            raise HTTPException(400, "ตั้งชื่อไฟล์ได้เมื่ออัปโหลดทีละไฟล์")
        return [service.ingest(f.filename or "", f.file.read(), name) for f in files]

    @api.delete("/documents/{name}")
    def delete_document(name: str):
        if name not in {d["name"] for d in service.list_docs()}:
            raise HTTPException(404, f"ไม่พบเอกสาร {name}")
        service.delete(name)
        return {"ok": True, "file": name}

    @api.post("/reindex")
    def reindex():
        return {"count": service.reindex_all()}

    @api.post("/ask")
    def ask(req: AskRequest):
        return service.ask(req.question, [m.model_dump() for m in req.history])

    return api


def make_server(cfg: dict, service: RAGService) -> uvicorn.Server:
    bc = cfg["backend"]
    config = uvicorn.Config(create_api(service), host=bc["host"], port=bc["port"], log_level="info",
                            log_config=None)  # None = use our root handlers (console + logs/)
    return uvicorn.Server(config)


if __name__ == "__main__":
    CFG = load_config()
    setup_logging(CFG)
    make_server(CFG, load_service(CFG)).run()
