"""Frontend: Gradio UI that talks to the backend REST API (backend.py) over HTTP.

  python frontend.py         # frontend only (backend must already be running at frontend.backend_url)
  python app.py              # backend + frontend together
"""
import logging
from pathlib import Path

import gradio as gr
import httpx

from rag.config import load_config
from rag.logging_setup import setup_logging

DOC_COLUMNS = ["file", "title", "chunks", "updated"]


def backend_url(cfg: dict) -> str:
    return cfg["frontend"].get("backend_url") or f"http://127.0.0.1:{cfg['backend']['port']}"


def _text(content) -> str:
    """Gradio message content may be a str or a list of {"type": "text", "text": ...}."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
    if isinstance(content, dict):
        return content.get("text", "")
    return ""


NAMING_TIPS = """**แนะนำการตั้งชื่อไฟล์** (ชื่อไฟล์คือชื่องาน ระบบและ LLM ใช้ชื่อนี้ช่วยเลือกว่าคำถามหมายถึงงานไหน)
- บอกว่า **ทำอะไร กับอะไร**: `คำกริยา_สิ่งที่ทำ` เช่น `deploy_web_app`, `backup_database`, `restart_nginx`, `export_adept_report`
- ใช้ภาษาอังกฤษตัวเล็ก คั่นคำด้วย `_` ไม่เว้นวรรค (ภาษาไทยใช้ได้ แต่ควรใช้แบบเดียวกันทั้งระบบ)
- เจาะจงพอที่จะแยกจากงานอื่น: `backup_mysql_prod` ดีกว่า `backup` / หลีกเลี่ยงชื่อกว้าง ๆ เช่น `doc1`, `manual`, `new`, `final_v2`
- 1 ไฟล์ = 1 งาน ถ้ามีหลายงานให้แยกไฟล์
- ชื่อซ้ำกับที่มีอยู่ = **เขียนทับ** (ใช้อัปเดตเอกสาร)
- ไม่ต้องใส่ `.md` ระบบเติมให้ / เว้นวรรคจะถูกแปลงเป็น `_` / อักขระพิเศษจะถูกตัดออก"""


DOC_TIPS = """**แนะนำการเขียนเอกสาร .md** (ช่วยให้ระบบเลือกเอกสารและค้นเนื้อหาได้แม่นขึ้น)
- **1 ไฟล์ = 1 งาน** ใช้ `#` บรรทัดแรกเป็นชื่องาน เช่น `# Deploy Web App ไป Production`
  ถ้าจำเป็นต้องรวมหลายงานในไฟล์เดียว ให้แต่ละงานเป็นหัวข้อ `#` ของตัวเอง
- **บรรทัดแรกใต้หัวข้อ บอกว่างานนี้คืออะไร** เช่น `User แจ้ง Map ข้อมูล DXT360 เข้า Adept ระบบ Essential`
  (LLM เห็นบรรทัดนี้ตอนเลือกเอกสาร ถ้าขึ้นต้นด้วย URL หรือ "1. เข้าเครื่อง..." จะเดายาก)
- **ตั้งหัวข้อให้สื่อความหมาย** `## Restart service หลัง deploy` ดีกว่า `## ขั้นตอนที่ 2` หรือ `## PROFILE`
- **ใส่คำที่ผู้ใช้จะใช้ถาม** ชื่อระบบ / ชื่อทีม / ชื่อเรียกอื่น เช่น `Adept`, `Essential`, `MM2`, `tech prod`
- **ใช้หัวข้อ markdown จริง** (`#`, `##`, `###`) ไม่ใช้แค่ตัวหนาแทนหัวข้อ ระบบแบ่งเนื้อหาตามหัวข้อ
- **ขั้นตอนเขียนเป็นข้อ ๆ** (1. 2. 3.) และใส่คำสั่งใน code block (```` ``` ````) ระบบจะคงคำสั่งไว้ตามต้นฉบับ
- ไฟล์ export จาก Google Docs / Word ใช้ได้ (ระบบตัด `***`, `\\#` ออกจากหัวข้อให้) แต่ต้องบันทึกเป็น UTF-8"""


def build_ui(cfg: dict) -> gr.Blocks:
    fc = cfg["frontend"]
    client = httpx.Client(base_url=backend_url(cfg), timeout=fc.get("request_timeout", 600))

    def call(method: str, path: str, **kw):
        """Call the backend; returns (json, None) or (None, error message)."""
        try:
            r = client.request(method, path, **kw)
            r.raise_for_status()
            return r.json(), None
        except httpx.HTTPStatusError as e:
            return None, f"backend ตอบ error {e.response.status_code}: {e.response.text[:300]}"
        except httpx.HTTPError as e:
            return None, f"เชื่อมต่อ backend ({client.base_url}) ไม่ได้: {e}"

    # ------------------------------------------------------------ add-data mode
    def refresh():
        docs, err = call("GET", "/documents")
        docs = docs or []
        table = [[d["name"], d["title"], d["n_chunks"], d["updated"]] for d in docs]
        return table, gr.update(choices=[d["name"] for d in docs], value=None), err

    def with_refresh(msg):
        table, choices, err = refresh()
        return (f"{msg}\n\n⚠️ {err}" if err else msg), table, choices

    def upload(files, name):
        if not files:
            return with_refresh("กรุณาเลือกไฟล์ .md")
        name = (name or "").strip()
        if name and len(files) > 1:
            return with_refresh("❌ ตั้งชื่อไฟล์ได้เมื่ออัปโหลดทีละไฟล์ (ลบชื่อออก หรือเลือกไฟล์เดียว)")
        paths = [Path(f if isinstance(f, str) else f.name) for f in files]
        res, err = call("POST", "/documents", data={"name": name} if name else None,
                        files=[("files", (p.name, p.read_bytes(), "text/markdown")) for p in paths])
        if err:
            return with_refresh(f"❌ {err}")
        return with_refresh("\n\n".join(
            f"{'✅' if r['ok'] else '❌'} **{r['file']}** — {r['message']}" for r in res))

    def delete(name):
        if not name:
            return with_refresh("กรุณาเลือกไฟล์ที่จะลบ")
        _, err = call("DELETE", f"/documents/{name}")
        return with_refresh(f"❌ {err}" if err else f"🗑️ ลบ **{name}** แล้ว")

    def reindex():
        res, err = call("POST", "/reindex")
        return with_refresh(f"❌ {err}" if err else f"🔄 reindex แล้ว {res['count']} ไฟล์")

    # ------------------------------------------------------------------ Q&A mode
    def format_answer(res: dict) -> str:
        if res["status"] == "unclear":
            text = res["answer"]
            if cfg["qc"].get("show_reason", True) and res["reason"]:
                text += f"\n\n_เหตุผล: {res['reason']}_"
            if res["candidates"]:
                text += "\n\n_งานที่อาจเกี่ยวข้อง: " + ", ".join(f"`{c}`" for c in res["candidates"]) + "_"
            return text
        text = res["answer"]
        if res["file"] and res["status"] == "ok":
            heads = list(dict.fromkeys(s["heading"] for s in res["sources"] if s["heading"]))[:3]
            text += f"\n\n---\n📄 อ้างอิง: `{res['file']}`"
            if heads:
                text += " — " + " | ".join(heads)
        return text

    def ask(question, history):
        history = history or []
        if not question or not question.strip():
            return "", history, {}
        payload = {
            "question": question,
            "history": [{"role": m["role"], "content": _text(m.get("content"))}
                        for m in history if isinstance(m, dict) and m.get("role") in ("user", "assistant")],
        }
        res, err = call("POST", "/ask", json=payload)
        if err:
            answer, debug = f"❌ {err}", {}
        else:
            answer = format_answer(res)
            if cfg.get("memory", {}).get("show_rewritten", True) and res["question"] != question.strip():
                answer = f"_🔎 ตีความคำถามว่า: {res['question']}_\n\n{answer}"
            debug = {k: res[k] for k in ("status", "reason", "file")} | res["debug"]
            debug["sources"] = [{k: s[k] for k in ("heading", "score")} for s in res["sources"]]
        history = history + [{"role": "user", "content": question},
                             {"role": "assistant", "content": answer}]
        return "", history, debug

    def make_chatbot():
        try:
            return gr.Chatbot(type="messages", height=520, label="ถามตอบ")
        except TypeError:  # newer gradio: messages format is the default
            return gr.Chatbot(height=520, label="ถามตอบ")

    with gr.Blocks(title="DevOps RAG Chatbot") as demo:
        gr.Markdown("# 🤖 DevOps RAG Chatbot\nถามคำถามเกี่ยวกับขั้นตอนการทำงานจากเอกสาร .md")

        with gr.Tab("💬 ถามตอบ"):
            chatbot = make_chatbot()
            with gr.Row():
                q_box = gr.Textbox(placeholder="เช่น: ขั้นตอน deploy web app ไป production ทำยังไง",
                                   show_label=False, scale=8)
                send_btn = gr.Button("ส่ง", variant="primary", scale=1)
            clear_btn = gr.Button("ล้างแชท")
            with gr.Accordion("รายละเอียด (debug: คะแนนการเลือกไฟล์ / chunk)", open=False):
                debug_json = gr.JSON()

            send_btn.click(ask, [q_box, chatbot], [q_box, chatbot, debug_json])
            q_box.submit(ask, [q_box, chatbot], [q_box, chatbot, debug_json])
            clear_btn.click(lambda: ([], {}), None, [chatbot, debug_json])

        with gr.Tab("📥 เพิ่มข้อมูล"):
            gr.Markdown("อัปโหลดไฟล์ `.md` (1 ไฟล์ = 1 งาน, **ตั้งชื่อไฟล์ให้สื่อถึงงาน** เช่น "
                        "`deploy_web_app.md`) — ถ้าชื่อซ้ำจะเขียนทับและ index ใหม่")
            file_in = gr.File(file_count="multiple", file_types=[".md"], label="ไฟล์ .md")
            name_in = gr.Textbox(label="ตั้งชื่อไฟล์ (ไม่บังคับ, ใช้ได้เมื่ออัปโหลดทีละไฟล์)",
                                 placeholder="เช่น deploy_web_app  (เว้นว่าง = ใช้ชื่อไฟล์เดิม)")
            with gr.Accordion("💡 ควรตั้งชื่อไฟล์แบบไหน", open=False):
                gr.Markdown(NAMING_TIPS)
            with gr.Accordion("📝 ควรเขียนเอกสารแบบไหน", open=False):
                gr.Markdown(DOC_TIPS)
            upload_btn = gr.Button("เพิ่มข้อมูล", variant="primary")
            status = gr.Markdown()
            docs = gr.Dataframe(headers=DOC_COLUMNS, interactive=False, label="เอกสารในระบบ")
            with gr.Row():
                del_dd = gr.Dropdown(choices=[], label="เลือกไฟล์ที่จะลบ", scale=4)
                del_btn = gr.Button("ลบ", variant="stop", scale=1)
                reindex_btn = gr.Button("Reindex ทั้งหมด", scale=1)

            upload_btn.click(upload, [file_in, name_in], [status, docs, del_dd])
            # suggest a name from the chosen file (single file only)
            file_in.change(lambda fs: Path(fs[0] if isinstance(fs[0], str) else fs[0].name).stem
                           if fs and len(fs) == 1 else "", file_in, name_in)
            del_btn.click(delete, del_dd, [status, docs, del_dd])
            reindex_btn.click(reindex, None, [status, docs, del_dd])

        # load the document list from the backend every time the page is opened
        demo.load(lambda: with_refresh("")[1:], None, [docs, del_dd])

    return demo


def launch(cfg: dict) -> None:
    fc = cfg["frontend"]
    build_ui(cfg).queue().launch(server_name=fc["host"], server_port=fc["port"])


if __name__ == "__main__":
    cfg = load_config()
    setup_logging(cfg)
    launch(cfg)
