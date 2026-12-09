"""RAG service: ingest .md files and answer questions with file routing + quality control.

Q&A flow (details: docs/FLOW.md)
  1. QC: question length / knowledge base not empty
  2. File routing (which task/file is the question about?)
       retrieval.file_routing = "llm" (default):
         the LLM sees file names + titles + headings and answers a number / NONE / UNCLEAR;
         embedding only pre-filters candidates; if the LLM is down -> embedding routing
       retrieval.file_routing = "embedding":
         a. explicit mention of a file name / document title in the question -> use it
         b. score = w * sim(question, file profile) + (1-w) * best sim(question, chunk in file)
            - top score < file_min_score          -> unclear (no related task)
            - top1 - top2 < file_ambiguity_margin -> ask LLM router, else unclear (ambiguous)
  3. Retrieve top-k chunks inside the chosen file; best < chunk_min_score -> unclear
  4. LLM answers from context only; replies UNCLEAR if context is insufficient -> unclear
"""
import logging
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np

from .chunker import chunk_markdown
from .embedder import Embedder
from .llm import make_llm
from .store import VectorStore

log = logging.getLogger(__name__)

ANSWER_SYSTEM = """คุณคือผู้ช่วยตอบคำถามเกี่ยวกับขั้นตอนการทำงาน (DevOps / operation runbook)
กฎ:
1. ตอบโดยใช้ข้อมูลใน CONTEXT เท่านั้น ห้ามเดาหรือแต่งข้อมูลเพิ่ม
2. ถ้า CONTEXT ไม่มีข้อมูลที่ตอบคำถามได้ หรือคำถามไม่ชัดเจนว่าต้องการอะไร ให้ตอบคำว่า UNCLEAR เพียงคำเดียว
3. ถ้าเป็นขั้นตอน ให้ตอบเป็นข้อ ๆ ตามลำดับ และคงคำสั่ง (command) / ค่า config ไว้ตามต้นฉบับใน code block
4. ตอบเป็นภาษาเดียวกับคำถาม กระชับ ตรงประเด็น"""

ROUTER_SYSTEM = """คุณมีหน้าที่ระบุว่าคำถามของผู้ใช้หมายถึงเอกสาร (งาน) ใด จากรายการที่ให้
แต่ละเอกสารมี: หมายเลข | ชื่อไฟล์ | ชื่อเรื่อง, หัวข้อพร้อมบรรทัดแรกของเนื้อหา และส่วนที่ใกล้เคียงคำถามที่สุดในเอกสารนั้น
รายการเรียงตามความใกล้เคียงจากระบบค้นหา (อันดับ 1 ใกล้ที่สุด) ใช้ประกอบการตัดสินใจ แต่ให้ดูเนื้อหาเป็นหลัก
- ถ้าคำถามเอ่ยชื่อที่ตรงหรือใกล้กับชื่อไฟล์/ชื่อเรื่อง (เช่น ชื่อทีม ชื่อระบบ) ให้ถือเป็นหลักฐานสำคัญ
- ถ้าเอกสารใดเอกสารหนึ่งน่าจะมีคำตอบชัดเจน ให้ตอบเฉพาะหมายเลขของเอกสารนั้น เช่น 2
- ถ้าเข้าได้กับหลายเอกสารพอ ๆ กันจนเลือกไม่ได้ ให้ตอบคำว่า UNCLEAR
- ถ้าไม่ตรงกับเอกสารใดเลย ให้ตอบคำว่า NONE
ห้ามตอบอย่างอื่น ห้ามอธิบาย"""

REWRITE_SYSTEM = """คุณมีหน้าที่เขียนคำถามล่าสุดของผู้ใช้ใหม่ให้เป็นคำถามที่สมบูรณ์ เข้าใจได้โดยไม่ต้องอ่านบทสนทนาก่อนหน้า
- ถ้าคำถามล่าสุดอ้างถึงสิ่งที่คุยกันก่อนหน้า (เช่น "แล้วขั้นตอนที่ 3 ล่ะ", "อันนั้นใช้คำสั่งอะไร", "ถ้า fail ทำไง") ให้เติมชื่องาน/เรื่องที่กำลังคุยลงไปให้ครบ
- ถ้าคำถามล่าสุดสมบูรณ์อยู่แล้ว หรือเปลี่ยนไปถามเรื่องใหม่ ให้ตอบคำถามเดิมทุกตัวอักษร
- ใช้ภาษาเดียวกับคำถามล่าสุด ห้ามตอบคำถาม ห้ามอธิบาย ให้ตอบเฉพาะคำถามที่เขียนใหม่เพียงบรรทัดเดียว"""


def _norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\.md$", "", s)
    return re.sub(r"[\s_\-\.\/]+", " ", s).strip()


class RAGService:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.docs_dir = Path(cfg["storage"]["docs_dir"])
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.store = VectorStore(cfg["storage"]["index_dir"])
        self.embedder = Embedder(cfg["embedding"])
        self.llm = make_llm(cfg["llm"])  # local: loads lazily on first use (or llm.load())
        if self.store.dim and self.store.dim != self.embedder.dim:
            log.warning("index dim %s != embedding dim %s -> please run reindex",
                        self.store.dim, self.embedder.dim)
        self._sync_docs()

    def _sync_docs(self):
        """Index .md files in docs_dir that are not in the index yet
        (e.g. the bundled app_usage_guide.md on a fresh clone, or files copied in by hand)."""
        indexed = {f["name"] for f in self.store.files}
        for p in sorted(self.docs_dir.glob("*.md")):
            if p.name not in indexed:
                self._index(p.name, p.read_text(encoding="utf-8-sig"))
                log.info("indexed new doc found in docs_dir: %s", p.name)

    # ================================================================== ingest
    @staticmethod
    def normalize_doc_name(name: str) -> str:
        """Clean a user-given document name: no folders, spaces -> "_", keep letters/digits
        (incl. Thai) and "_-.", always ends with ".md".  e.g. "Deploy web app" -> "Deploy_web_app.md"."""
        name = Path((name or "").strip()).name
        name = re.sub(r"\s+", "_", name)
        # keep letters (L), combining marks (M: Thai vowels/tone marks) and digits (N); \w drops marks
        name = "".join(c for c in name if c in "_-." or unicodedata.category(c)[0] in "LMN").strip("._-")
        if name.lower().endswith(".md"):
            name = name[:-3].rstrip("._-")
        return f"{name}.md" if name else ""

    def ingest(self, filename: str, content: bytes | str, name: str | None = None) -> dict:
        """Add / replace a document. `name` = optional new document name (else the file name)."""
        if name and name.strip():
            name = self.normalize_doc_name(name)
            if not name:
                return {"ok": False, "file": filename, "message": "ชื่อไฟล์ไม่ถูกต้อง"}
        else:
            name = Path(filename).name
        if not name.lower().endswith(".md"):
            return {"ok": False, "file": name, "message": "รองรับเฉพาะไฟล์ .md"}
        if isinstance(content, bytes):
            try:
                content = content.decode("utf-8-sig")
            except UnicodeDecodeError:
                return {"ok": False, "file": name, "message": "ไฟล์ต้องเป็น UTF-8"}
        if not content.strip():
            return {"ok": False, "file": name, "message": "ไฟล์ว่าง"}

        (self.docs_dir / name).write_text(content, encoding="utf-8")
        self._index(name, content)
        n = sum(1 for c in self.store.chunks if c["file"] == name)
        return {"ok": True, "file": name, "message": f"เพิ่มแล้ว ({n} chunks)"}

    def _index(self, name: str, content: str):
        ch = self.cfg["chunking"]
        parsed = chunk_markdown(content, ch["max_chars"], ch["overlap"])
        stem = _norm(name)
        # no single H1 -> readable title from the file name ("TechProd_Task.md" -> "TechProd Task")
        title = parsed["title"] or re.sub(r"[_\-]+", " ", Path(name).stem).strip()

        # file profile = what the "task" is: file name + title + headings + intro
        intro = parsed["chunks"][0]["text"][:400] if parsed["chunks"] else ""
        profile = "\n".join([f"งาน: {stem}", title, *parsed["headings"][:40], intro])

        chunk_texts = [
            f"[{stem}] {title}\n{c['heading']}\n{c['text']}" for c in parsed["chunks"]
        ]
        vecs = self.embedder.encode_docs([profile] + chunk_texts)
        chunks = [{"file": name, "heading": c["heading"], "text": c["text"]} for c in parsed["chunks"]]
        meta = {
            "name": name,
            "title": title,
            "headings": parsed["headings"][:40],
            "sections": [{"heading": s["heading"], "snippet": s["snippet"][:160]}
                         for s in parsed["sections"][:40]],
            "n_chunks": len(chunks),
            "updated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        self.store.upsert_file(meta, vecs[0], chunks, vecs[1:])

    def delete(self, name: str):
        self.store.remove_file(name)
        p = self.docs_dir / Path(name).name
        if p.exists():
            p.unlink()

    def reindex_all(self) -> int:
        """Rebuild index from docs_dir (e.g. after changing embedding model / chunk size)."""
        self.store.clear()
        files = sorted(self.docs_dir.glob("*.md"))
        for p in files:
            self._index(p.name, p.read_text(encoding="utf-8-sig"))
        return len(files)

    def list_docs(self) -> list[dict]:
        return list(self.store.files)

    # ========================================================= ask helpers
    def _unclear(self, reason: str, debug: dict | None = None, candidates=None) -> dict:
        return {
            "status": "unclear",
            "answer": self.cfg.get("unclear_message", "input ไม่ชัดเจน"),
            "reason": reason,
            "candidates": candidates or [],
            "file": None,
            "sources": [],
            "debug": debug or {},
        }

    def _explicit_files(self, question: str) -> list[str]:
        """Files whose name or H1 title is mentioned in the question."""
        qn = _norm(question)
        q_compact = qn.replace(" ", "")
        hits = []
        for f in self.store.files:
            for label in (_norm(f["name"]), _norm(f.get("title", ""))):
                if len(label) < 3:
                    continue
                if label in qn or label.replace(" ", "") in q_compact:
                    hits.append(f["name"])
                    break
                toks = [t for t in label.split() if len(t) >= 3]
                if len(toks) >= 2 and sum(t in qn for t in toks) / len(toks) >= 0.75:
                    hits.append(f["name"])
                    break
        return hits

    def _llm_route(self, question: str, candidates: list[str],
                   evidence: dict[str, dict] | None = None) -> tuple[str, str | None]:
        """Ask the LLM which file the question is about.
        evidence = {file: {"heading", "text"}} best-matching chunk of each candidate (optional).
        Returns (verdict, file): verdict = "ok" | "unclear" | "none" | "error"."""
        rc = self.cfg["retrieval"]
        by_name = {f["name"]: f for f in self.store.files}
        n_heads = rc.get("llm_router_headings", 15)
        n_snip = rc.get("llm_router_snippet_chars", 80)
        n_evid = rc.get("llm_router_evidence_chars", 300)
        blocks = []
        for i, name in enumerate(candidates, 1):
            f = by_name[name]
            secs = f.get("sections") or [{"heading": h, "snippet": ""} for h in f["headings"]]
            heads = "; ".join(
                f"{s['heading']} ({s['snippet'][:n_snip]})" if s["snippet"] else s["heading"]
                for s in secs[:n_heads])
            block = f"{i}. {name} | {f['title']}\n   หัวข้อ: {heads}"
            ev = (evidence or {}).get(name)
            if ev:
                text = re.sub(r"\s+", " ", ev["text"])[:n_evid]
                block += f"\n   ส่วนที่ใกล้คำถามที่สุด: [{ev['heading']}] {text}"
            blocks.append(block)
        msg = "เอกสาร:\n" + "\n\n".join(blocks) + f"\n\nคำถาม: {question}\nคำตอบ:"
        try:
            out = self.llm.chat(
                [{"role": "system", "content": ROUTER_SYSTEM}, {"role": "user", "content": msg}],
                max_tokens=16, temperature=0.0,
            )
        except Exception as e:
            log.warning("LLM router failed: %s", e)
            return "error", None
        up = out.strip().upper()
        if "NONE" in up:
            return "none", None
        m = re.search(r"\d+", up)
        if m and "UNCLEAR" not in up:
            idx = int(m.group(0)) - 1
            if 0 <= idx < len(candidates):
                return "ok", candidates[idx]
        return "unclear", None

    # ============================================================ chat memory
    @staticmethod
    def _msg_text(content) -> str:
        """Gradio message content may be a str or a list of {"type": "text", "text": ...}."""
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = " ".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
        elif isinstance(content, dict):
            text = content.get("text", "")
        else:
            text = ""
        return text.split("\n\n---\n📄")[0].strip()  # drop the "📄 อ้างอิง" footer added by the UI

    def _rewrite_question(self, question: str, history: list[dict]) -> str:
        """Turn a follow-up question into a standalone one using the recent chat turns."""
        mc = self.cfg.get("memory", {})
        max_turns, max_chars = mc.get("max_turns", 3), mc.get("max_chars_per_message", 500)
        msgs = [m for m in history if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
        msgs = msgs[-max_turns * 2:]
        lines = []
        for m in msgs:
            text = self._msg_text(m.get("content"))
            if text:
                who = "ผู้ใช้" if m["role"] == "user" else "ผู้ช่วย"
                lines.append(f"{who}: {text[:max_chars]}")
        if not lines:
            return question
        user = "บทสนทนาก่อนหน้า:\n" + "\n".join(lines) + f"\n\nคำถามล่าสุด: {question}\nคำถามที่เขียนใหม่:"
        try:
            out = self.llm.chat(
                [{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": user}],
                max_tokens=128, temperature=0.0,
            )
        except Exception as e:
            log.warning("question rewrite failed, using the original question: %s", e)
            return question
        out = out.strip().splitlines()[0].strip().strip('"“”') if out.strip() else ""
        out = re.sub(r"^(คำถามที่เขียนใหม่|คำถาม)\s*[:：]\s*", "", out)
        return out or question

    # ===================================================================== ask
    def ask(self, question: str, history: list[dict] | None = None) -> dict:
        """Answer a question. `history` = previous chat messages [{"role", "content"}];
        if given (and memory.enabled), a follow-up question is first rewritten into a
        standalone question so that file routing / retrieval work as for a fresh question."""
        q = (question or "").strip()
        rewritten = q
        if history and self.cfg.get("memory", {}).get("enabled", True) and q:
            rewritten = self._rewrite_question(q, history)
            same = lambda s: re.sub(r"[\W_]+", "", s.lower())  # noqa: E731
            if same(rewritten) == same(q):  # only case / spacing / punctuation changed
                rewritten = q
        res = self._ask_standalone(rewritten)
        res["question"] = rewritten
        res["debug"] = {"original_question": q, "rewritten_question": rewritten,
                        "rewritten": rewritten != q, **res["debug"]}
        return res

    def _ask_standalone(self, question: str) -> dict:
        qc, rc = self.cfg["qc"], self.cfg["retrieval"]
        q = (question or "").strip()

        # ---- 1. basic QC
        if len(q) < qc["min_question_chars"]:
            return self._unclear("คำถามสั้นเกินไป")
        with self.store.lock:
            if not self.store.files:
                return self._unclear("ยังไม่มีข้อมูลในระบบ กรุณาเพิ่มไฟล์ .md ก่อน")
            files = list(self.store.files)
            names = [f["name"] for f in files]
            file_emb = self.store.file_emb
            chunks = list(self.store.chunks)
            chunk_emb = self.store.chunk_emb
            chunk_fidx = self.store.chunk_file_index()

        qv = self.embedder.encode_query(q)

        # ---- 2. file routing
        w = rc.get("file_profile_weight", 0.5)
        profile_s = file_emb @ qv
        chunk_s = chunk_emb @ qv
        best_chunk = np.full(len(files), -1.0, dtype=np.float32)
        np.maximum.at(best_chunk, chunk_fidx, chunk_s)
        file_s = w * profile_s + (1 - w) * best_chunk
        order = np.argsort(-file_s)
        ranking = [
            {"file": names[i], "score": round(float(file_s[i]), 4),
             "profile": round(float(profile_s[i]), 4), "best_chunk": round(float(best_chunk[i]), 4)}
            for i in order[:5]
        ]
        debug = {"file_ranking": ranking}

        explicit = self._explicit_files(q)
        debug["explicit_mention"] = explicit
        mode = rc.get("file_routing", "llm")
        chosen = None

        if mode == "llm":
            # LLM decides the file; embedding only pre-filters when there are many docs
            max_files = rc.get("llm_router_max_files", 30)
            cands = [names[i] for i in order[:max_files]]
            cands += [e for e in explicit if e not in cands]
            # evidence for the LLM: the best-matching chunk of each candidate file
            evidence = {}
            for name in cands:
                fi_ = names.index(name)
                idx_ = np.where(chunk_fidx == fi_)[0]
                if len(idx_):
                    best = idx_[np.argmax(chunk_s[idx_])]
                    evidence[name] = {"heading": chunks[best]["heading"], "text": chunks[best]["text"]}
            verdict, chosen = self._llm_route(q, cands, evidence)
            debug["llm_router"] = {"candidates": len(cands), "verdict": verdict, "llm_choice": chosen}
            if verdict == "ok":
                debug["route"] = "llm"
                # guard: small LLMs sometimes override a clear embedding winner on a keyword match.
                # if the LLM's file scores far below the top file and was not named in the question,
                # trust the embedding ranking instead.
                margin = rc.get("llm_router_override_margin", 0.1)
                top = order[0]
                if (margin and chosen != names[top] and chosen not in explicit
                        and file_s[top] - file_s[names.index(chosen)] > margin):
                    debug["llm_router"]["overridden"] = True
                    chosen, debug["route"] = names[top], "llm_overridden_by_similarity"
            elif verdict == "none":
                return self._unclear("ไม่พบงานที่เกี่ยวข้องกับคำถาม", debug)
            elif verdict == "unclear":
                close = explicit or [names[i] for i in order[:3]]
                return self._unclear("คำถามกำกวม ไม่แน่ใจว่าหมายถึงงานไหน", debug, close)
            else:
                log.warning("LLM routing unavailable -> fallback to embedding routing")
                chosen = None  # fall through to embedding routing below

        if chosen is None:
            if len(explicit) == 1:
                chosen, debug["route"] = explicit[0], "explicit"
            elif len(explicit) > 1:
                verdict, chosen = (self._llm_route(q, explicit) if qc.get("use_llm_router")
                                   else ("unclear", None))
                if not chosen:
                    return self._unclear("คำถามอ้างถึงหลายงาน กรุณาระบุงานเดียว", debug, explicit)
                debug["route"] = "llm_router(explicit)"
            else:
                top = order[0]
                if file_s[top] < qc["file_min_score"]:
                    return self._unclear("ไม่พบงานที่เกี่ยวข้องกับคำถาม", debug)
                close = [names[i] for i in order if file_s[top] - file_s[i] < qc["file_ambiguity_margin"]]
                if len(close) > 1:
                    verdict, chosen = (self._llm_route(q, close) if qc.get("use_llm_router")
                                       else ("unclear", None))
                    if not chosen:
                        return self._unclear("คำถามกำกวม ไม่แน่ใจว่าหมายถึงงานไหน", debug, close)
                    debug["route"] = "llm_router(ambiguous)"
                else:
                    chosen, debug["route"] = names[top], "similarity"
        debug["chosen_file"] = chosen

        # ---- 3. retrieve chunks inside the chosen file
        fi = names.index(chosen)
        idx = np.where(chunk_fidx == fi)[0]
        idx = idx[np.argsort(-chunk_s[idx])][: rc["top_k"]]
        top_chunk = float(chunk_s[idx[0]]) if len(idx) else -1.0
        debug["top_chunk_score"] = round(top_chunk, 4)
        # file picked by name / by the LLM is trusted even with a lower chunk score
        trusted = debug["route"].startswith(("llm", "explicit"))
        min_chunk = qc["chunk_min_score"] * (0.8 if trusted else 1.0)
        if top_chunk < min_chunk:
            return self._unclear(f"ไม่พบข้อมูลที่ตอบคำถามนี้ในงาน '{chosen}'", debug)

        sources = [
            {"file": chosen, "heading": chunks[i]["heading"], "text": chunks[i]["text"],
             "score": round(float(chunk_s[i]), 4)}
            for i in idx
        ]

        # ---- 4. generate
        title = files[fi]["title"]
        context = "\n\n".join(
            f"[{n}] ({s['heading'] or title})\n{s['text']}" for n, s in enumerate(sources, 1)
        )
        user = f"เอกสาร: {chosen} ({title})\n\nCONTEXT:\n{context}\n\nคำถาม: {q}"
        try:
            answer = self.llm.chat([
                {"role": "system", "content": ANSWER_SYSTEM},
                {"role": "user", "content": user},
            ])
        except Exception as e:
            log.exception("LLM call failed")
            return {"status": "error", "answer": f"เรียก LLM ไม่สำเร็จ: {e}", "reason": "",
                    "candidates": [], "file": chosen, "sources": sources, "debug": debug}

        if not answer or re.match(r"^\W*UNCLEAR\b", answer, re.I):
            return self._unclear(f"ข้อมูลในงาน '{chosen}' ไม่เพียงพอที่จะตอบคำถามนี้", debug)

        return {"status": "ok", "answer": answer, "reason": "", "candidates": [],
                "file": chosen, "sources": sources, "debug": debug}
