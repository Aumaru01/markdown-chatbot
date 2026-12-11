# DevOps RAG Chatbot

Chatbot ตอบคำถามขั้นตอนการทำงานจากไฟล์ `.md` โดยใช้ RAG + LLM ที่รันบน vLLM ในเครื่อง

- **โหมดเพิ่มข้อมูล**: อัปโหลดไฟล์ `.md` (1 ไฟล์ = 1 งาน ชื่อไฟล์ควรสื่อถึงงาน)
- **โหมดถามตอบ**: LLM เลือกก่อนว่าคำถามหมายถึงงาน/ไฟล์ไหน แล้วค้นเนื้อหาในไฟล์นั้นมาตอบ
- **Quality control**: ถ้าไม่มีข้อมูล หรือคำถามไม่ชัดเจน/กำกวม จะตอบ `input ไม่ชัดเจน` พร้อมเหตุผล
- **แยก frontend / backend**: backend = REST API (FastAPI) ที่โหลด LLM ด้วย `vllm.LLM(...)` + RAG ส่วน frontend = หน้าเว็บ Gradio ที่เรียก API นั้น
- **รันคำสั่งเดียว**: `python app.py` เปิดทั้ง backend (port 8000) และ frontend (port 7860)

> flow การทำงานแบบละเอียดทีละขั้น (พร้อม diagram) อยู่ที่ [docs/FLOW.md](docs/FLOW.md)
> อยากเข้าใจหลักการ RAG ทั้งกระบวนการแบบเล่าเรื่อง อ่าน [docs/RAG_ESSAY.md](docs/RAG_ESSAY.md)

---

## สารบัญ

- [ความต้องการของระบบ](#ความต้องการของระบบ)
- [ติดตั้ง](#ติดตั้ง)
- [รัน](#รัน)
- [โครงสร้างโปรเจ็กต์](#โครงสร้างโปรเจ็กต์)
- [รายละเอียดแต่ละโมดูล](#รายละเอียดแต่ละโมดูล)
- [ข้อมูลที่เก็บบน disk](#ข้อมูลที่เก็บบน-disk)
- [การทำงานของโหมดถามตอบ (สรุป)](#การทำงานของโหมดถามตอบ-สรุป)
- [config.yaml](#configyaml)
- [ปรับจูน threshold](#ปรับจูน-threshold)
- [แนวทางแก้ไข / ต่อยอดโค้ด](#แนวทางแก้ไข--ต่อยอดโค้ด)
- [แก้ปัญหาที่พบบ่อย](#แก้ปัญหาที่พบบ่อย)

---

## ความต้องการของระบบ

- Linux + NVIDIA GPU (vLLM ไม่รองรับ Windows โดยตรง ถ้าใช้ Windows ให้รันใน WSL)
- Python 3.10
- โมเดลเก็บไว้ในเครื่อง 2 ตัว:
  - **LLM** เช่น `gemma-4-E4B-it` (ค่าปัจจุบันใน config) หรือ `Qwen2.5-7B-Instruct`
  - **Embedding** แนะนำ `BAAI/bge-m3` เพราะรองรับภาษาไทยดี

เวอร์ชันที่ pin ไว้ใน `requirements.txt` และเหตุผล:

| package | เวอร์ชัน | เหตุผล |
|---|---|---|
| `vllm` | `0.24.0` | ทดสอบแล้วกับ gemma4 จะดึง `torch==2.11.0` มาด้วย |
| `transformers` | `5.12.1` | 5.20+ ใช้กับ vLLM 0.24 ไม่ได้ (gemma4 error `head_dim is a per-layer attribute`) |

---

## ติดตั้ง

```bash
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

ดาวน์โหลดโมเดลมาเก็บในเครื่อง แล้วแก้ path ใน `config.yaml`

```bash
huggingface-cli download BAAI/bge-m3 --local-dir /models/bge-m3
huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir /models/Qwen2.5-7B-Instruct
```

```yaml
llm:
  model_path: "/models/Qwen2.5-7B-Instruct"
embedding:
  model_path: "/models/bge-m3"
```

---

## รัน

### Backend + Frontend (คำสั่งเดียว)

```bash
venv/bin/python app.py                    # backend http://127.0.0.1:8000 + frontend http://127.0.0.1:7860
venv/bin/python app.py --only backend     # เฉพาะ backend (= python backend.py)
venv/bin/python app.py --only frontend    # เฉพาะ frontend (= python frontend.py) ต้องมี backend รันอยู่แล้ว
```

- backend โหลด LLM ด้วย `vllm.LLM(...)` (ประมาณ 1–3 นาที) แล้วโหลด embedder จากนั้นเปิด API ที่ `backend.port`
- frontend เปิดที่ `frontend.port` และเรียก backend ผ่าน HTTP ตาม `frontend.backend_url`
- API docs (Swagger) ดูได้ที่ http://127.0.0.1:8000/docs
- แยกรันได้ เช่น เปิด backend ค้างไว้ แล้ว restart เฉพาะ frontend โดยไม่ต้องรอโหลดโมเดลใหม่ หรือรัน frontend บนอีกเครื่อง (ตั้ง `backend.host: "0.0.0.0"` และ `frontend.backend_url`)
- ใช้ config ไฟล์อื่น: `python app.py --config /path/to/config.yaml` หรือ env `RAG_CONFIG`

### REST API

| method | path | body | ผลลัพธ์ |
|---|---|---|---|
| `GET` | `/health` | – | `{status, llm_loaded, documents}` |
| `GET` | `/documents` | – | รายการเอกสาร `[{name, title, headings, n_chunks, updated}]` |
| `POST` | `/documents` | multipart: `files` (1 ไฟล์ขึ้นไป), `name` (ไม่บังคับ ตั้งชื่อใหม่ ใช้ได้เมื่อมี 1 ไฟล์) | `[{ok, file, message}]` |
| `DELETE` | `/documents/{name}` | – | `{ok, file}` / 404 ถ้าไม่พบ |
| `POST` | `/reindex` | – | `{count}` |
| `POST` | `/ask` | `{"question": str, "history": [{"role", "content"}]}` | ผลลัพธ์ของ `RAGService.ask()` (ดูหัวข้อ `rag/pipeline.py`) |

```bash
curl -F "files=@my_doc.md" -F "name=restart_nginx" http://127.0.0.1:8000/documents
curl -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' -d '{"question": "restart nginx ทำยังไง"}'
```

### CLI

CLI โหลด LLM เองเฉพาะคำสั่ง `ask` (ครั้งแรกใช้เวลาโหลดโมเดล) ส่วน `ingest` / `list` / `delete` / `reindex` ไม่โหลด LLM
ถ้าเปิด `app.py` ค้างไว้ GPU อาจไม่พอให้ CLI โหลดโมเดลอีกตัว ให้ถามผ่านหน้าเว็บหรือ `POST /ask` แทน

```bash
python cli.py ingest examples/*.md                          # เพิ่มเอกสาร
python cli.py ask "deploy web app ขึ้น production ทำยังไง" --debug
python cli.py list                                          # รายการเอกสารในระบบ
python cli.py delete deploy_web_app.md
python cli.py reindex                                       # index ใหม่ทั้งหมด
```

---

## โครงสร้างโปรเจ็กต์

```
rag_chatbot/
├── app.py                    # จุดเริ่มต้น: เปิด backend (thread) + frontend ในคำสั่งเดียว
├── backend.py                # REST API (FastAPI): โหลด LLM + RAGService
├── frontend.py               # หน้าเว็บ Gradio เรียก backend ผ่าน HTTP
├── cli.py                    # command line: ingest / ask / list / delete / reindex
├── config.yaml               # ค่าตั้งทั้งหมด (โมเดล, chunking, retrieval, QC, port frontend/backend)
├── requirements.txt
├── .gitignore
├── README.md
│
├── rag/                      # แกนหลักของระบบ (ไม่ผูกกับ UI)
│   ├── __init__.py
│   ├── config.py             # โหลด config.yaml + แปลง path relative
│   ├── pipeline.py           # RAGService: ingest, เลือกไฟล์, QC, สร้างคำตอบ  ← หัวใจของระบบ
│   ├── chunker.py            # แบ่ง markdown เป็น chunk ตามหัวข้อ
│   ├── embedder.py           # embedding model (sentence-transformers)
│   ├── store.py              # vector store (numpy + json)
│   ├── llm.py                # LocalLLM: โหลดโมเดลด้วย vllm.LLM ใน process (MODEL_STATE)
│   └── logging_setup.py      # log ออก console + ไฟล์รายวัน logs/YYYY-MM-DD.log (เก็บ 7 วัน)
│
├── docs/
│   ├── FLOW.md               # flow การทำงานแบบละเอียด + diagram
│   └── RAG_ESSAY.md          # เรียงความอธิบาย RAG ทั้งกระบวนการ (สำหรับศึกษา)
│
├── examples/                 # ไฟล์ .md ตัวอย่าง (ไม่ได้อยู่ในระบบ จนกว่าจะ ingest)
│   ├── deploy_web_app.md
│   └── backup_database.md
│
├── data/
│   ├── docs/                 # ไฟล์ .md ทั้งหมดในระบบ
│   │   └── app_usage_guide.md    # คู่มือวิธีใช้ app (commit ไว้ ไฟล์อื่นใน .gitignore)
│   └── index/                # vector index (ไม่ commit สร้างใหม่ได้ด้วย reindex)
│
├── logs/                     # log รายวัน YYYY-MM-DD.log (ไม่ commit ลบอัตโนมัติเมื่อเกิน 7 วัน)
└── venv/                     # virtualenv (ไม่ commit)
```

### การเรียกใช้กันระหว่างโมดูล

```mermaid
flowchart TD
    APP[app.py] --> BE[backend.py<br/>FastAPI :8000]
    APP --> FE[frontend.py<br/>Gradio :7860]
    FE -- HTTP --> BE
    BE --> SVC[rag/pipeline.py<br/>RAGService]
    CLI[cli.py] --> SVC
    SVC --> CH[rag/chunker.py]
    SVC --> EMB[rag/embedder.py]
    SVC --> ST[rag/store.py]
    BE -->|load ก่อน embedder| LLM
    SVC --> LLM[rag/llm.py<br/>make_llm]
    LLM --> LOC[vllm.LLM<br/>MODEL_STATE ใน process]
```

กฎของโครงสร้าง:
- `rag/` ไม่ import จาก `app.py`, `backend.py`, `frontend.py` หรือ `cli.py`
- frontend ไม่ import `rag.pipeline` และไม่โหลดโมเดล คุยกับ backend ผ่าน HTTP อย่างเดียว จึงแยกไปรันเครื่องอื่นได้
- backend และ CLI เรียกระบบผ่าน `RAGService` อย่างเดียว ไม่แตะ store / embedder โดยตรง

---

## รายละเอียดแต่ละโมดูล

### `app.py`: จุดเริ่มต้น

`python app.py [--only backend|frontend] [--config path]`
1. `load_config()`
2. `backend.load_service(cfg)` โหลด LLM (`vllm.LLM` → `MODEL_STATE`) **ก่อน** embedder แล้วสร้าง `RAGService`
3. `backend.make_server()` สร้าง uvicorn server แล้วรันใน background thread และรอจน `server.started`
4. `frontend.launch(cfg)` เปิด Gradio ใน main thread (blocking) เมื่อปิด จะสั่ง `server.should_exit` ให้ backend ปิดตาม

### `backend.py`: REST API (FastAPI)

| ฟังก์ชัน | หน้าที่ |
|---|---|
| `load_service(cfg)` | โหลด LLM แล้วสร้าง `RAGService` |
| `create_api(service)` | สร้าง FastAPI app และ endpoint ทั้งหมด (ดูหัวข้อ [REST API](#rest-api)) handler เป็น sync จึงรันใน thread pool ส่วน LLM ใช้ lock ต่อคิวกันเอง |
| `make_server(cfg, service)` | สร้าง `uvicorn.Server` ที่ `backend.host:backend.port` |

### `frontend.py`: หน้าเว็บ (Gradio)

ไม่โหลดโมเดล ทุกปุ่มเรียก backend ผ่าน `httpx` (`frontend.backend_url`, timeout `frontend.request_timeout`)
ถ้าเรียก backend ไม่ได้ จะแสดงข้อความ error ในหน้าเว็บแทนการล่ม

| ฟังก์ชัน (ใน `build_ui`) | หน้าที่ |
|---|---|
| `call(method, path)` | เรียก backend คืน `(json, error)` |
| `upload(files, name)` | `POST /documents` ส่ง `name` ไปด้วยถ้าตั้งชื่อ (อนุญาตเฉพาะ 1 ไฟล์) |
| `delete(name)` / `reindex()` | `DELETE /documents/{name}` / `POST /reindex` |
| `refresh()` | `GET /documents` สำหรับตารางและ dropdown (เรียกตอนเปิดหน้าเว็บด้วย `demo.load`) |
| `ask(question, history)` | `POST /ask` พร้อมประวัติแชต แล้วจัดรูปคำตอบ (🔎 ตีความคำถาม, 📄 อ้างอิง) และ debug |
| `format_answer(res)` | แปลงผลลัพธ์เป็นข้อความแสดงผล |

แท็บ UI:
- **💬 ถามตอบ**: แชต, ปุ่มส่ง / ล้างแชท, แผง debug (JSON)
- **📥 เพิ่มข้อมูล**: อัปโหลดไฟล์, ช่อง **ตั้งชื่อไฟล์** (เสนอชื่อไฟล์เดิมให้อัตโนมัติ), คำแนะนำการตั้งชื่อ (`NAMING_TIPS`), คำแนะนำการเขียนเอกสาร (`DOC_TIPS`), ตารางเอกสาร, ลบ, Reindex

### `cli.py`: Command line

ใช้ `argparse` มี subcommand: `ingest`, `ask [--debug]`, `list`, `delete`, `reindex` และ option `--config`
CLI สร้าง `RAGService` เอง LLM จะถูกโหลดตอนเรียก `ask` ครั้งแรก (lazy)

### `rag/logging_setup.py`

`setup_logging(cfg, console_level=None)` เรียกครั้งเดียวตอนเริ่มโปรแกรม (`app.py`, `backend.py`, `frontend.py`, `cli.py`)
- ส่ง log ออก 2 ทาง: console และ `DailyFileHandler`
- `DailyFileHandler` เขียนลง `logs/YYYY-MM-DD.log` และเปลี่ยนไฟล์เองเมื่อข้ามวัน
- ลบไฟล์ log ที่เก่ากว่า `logging.retention_days` ตอนเริ่มโปรแกรมและทุกครั้งที่ข้ามวัน (ลบเฉพาะไฟล์ชื่อรูปแบบ `YYYY-MM-DD.log`)
- log ของ uvicorn (`log_config=None`) และ vLLM (`VLLM_CONFIGURE_LOGGING=0`) ถูกส่งเข้ามาที่เดียวกัน
- CLI แสดงบน console เฉพาะ WARNING ขึ้นไป แต่ในไฟล์มีครบ

### `rag/config.py`

`load_config(path=None)` อ่าน path ตามลำดับ: argument, env `RAG_CONFIG`, `config.yaml` ที่ root
แล้วแปลง `storage.docs_dir`, `storage.index_dir` ที่เป็น relative ให้อิงจาก root ของโปรเจ็กต์ (`ROOT`)
ทำให้รันจาก directory ไหนก็ได้

### `rag/pipeline.py`: `RAGService`

| method | หน้าที่ |
|---|---|
| `__init__(cfg)` | สร้าง `VectorStore`, `Embedder`, LLM (`make_llm`) เตือนถ้ามิติเวกเตอร์ใน index ไม่ตรงกับโมเดล แล้วเรียก `_sync_docs()` |
| `_sync_docs()` | index ไฟล์ `.md` ใน `docs_dir` ที่ยังไม่อยู่ใน index (เช่น คู่มือตอน clone ใหม่) |
| `normalize_doc_name(name)` | ทำความสะอาดชื่อที่ผู้ใช้ตั้ง: ตัด path, เว้นวรรค → `_`, เหลือเฉพาะตัวอักษร (รวมสระ/วรรณยุกต์ไทย) ตัวเลข `_-.` และเติม `.md` |
| `ingest(filename, content, name=None)` | ถ้ามี `name` ใช้ชื่อนั้น (ผ่าน `normalize_doc_name`) แทนชื่อไฟล์ ตรวจไฟล์ (`.md`, UTF-8, ไม่ว่าง) บันทึกลง `docs_dir` แล้วเรียก `_index()` คืน `{ok, file, message}` |
| `_index(name, content)` | chunk → สร้างข้อความ file profile + chunk → embed → `store.upsert_file()` |
| `delete(name)` | ลบออกจาก index และลบไฟล์ใน `docs_dir` |
| `reindex_all()` | ล้าง index แล้ว index ทุกไฟล์ใน `docs_dir` ใหม่ |
| `list_docs()` | metadata ของทุกไฟล์ |
| `ask(question, history=None)` | จุดเข้าของการถามตอบ: ถ้ามี `history` จะเขียนคำถามต่อเนื่องให้สมบูรณ์ก่อน (`_rewrite_question`) แล้วเรียก `_ask_standalone()` |
| `_rewrite_question(q, history)` | ส่งบทสนทนาล่าสุด `memory.max_turns` รอบให้ LLM เขียนคำถามใหม่ให้สมบูรณ์ ถ้าเรียก LLM ไม่ได้ใช้คำถามเดิม |
| `_ask_standalone(q)` | flow ถามตอบของคำถามเดียว (ดูหัวข้อ[การทำงานของโหมดถามตอบ](#การทำงานของโหมดถามตอบ-สรุป)) |
| `_explicit_files(q)` | หาไฟล์ที่ชื่อไฟล์หรือ title ถูกพิมพ์ไว้ในคำถาม |
| `_llm_route(q, candidates)` | ให้ LLM เลือกไฟล์ คืน `(verdict, file)` โดย verdict เป็น `ok` / `unclear` / `none` / `error` |
| `_unclear(reason, debug, candidates)` | สร้างผลลัพธ์แบบ "input ไม่ชัดเจน" |

ค่าคงที่ prompt (แก้ได้ที่ต้นไฟล์):
- `ANSWER_SYSTEM`: กฎการตอบ ตอบจาก CONTEXT เท่านั้น ถ้าข้อมูลไม่พอให้ตอบ `UNCLEAR` ถ้าเป็นขั้นตอนให้ตอบเป็นข้อ ๆ
- `ROUTER_SYSTEM`: กฎการเลือกไฟล์ ให้ตอบเลขไฟล์ / `UNCLEAR` / `NONE`

รูปแบบผลลัพธ์ของ `ask()`:

```python
{
  "status": "ok" | "unclear" | "error",
  "answer": str,                 # คำตอบ หรือ unclear_message
  "reason": str,                 # เหตุผล (กรณี unclear)
  "candidates": list[str],       # งานที่อาจเกี่ยวข้อง (กรณีกำกวม)
  "file": str | None,            # ไฟล์ที่ใช้ตอบ
  "sources": [{"file", "heading", "text", "score"}],
  "question": str,               # คำถามที่ใช้จริง (หลังเขียนใหม่)
  "debug": {"original_question", "rewritten_question", "rewritten", "file_ranking", "explicit_mention", "llm_router", "route",
            "chosen_file", "top_chunk_score"},
}
```

### `rag/chunker.py`

- `parse_markdown(md)` คืน `(title, headings, sections)`
  - ไม่นับ `#` ที่อยู่ใน code block เป็นหัวข้อ
  - แต่ละ section เก็บ heading path เช่น `A > B > C`
- `_split_long(text, max_chars, overlap)` ตัด section ที่ยาวเกินตามย่อหน้า โดยให้ chunk ถัดไปมีข้อความซ้อนท้ายของ chunk ก่อนหน้า
- `chunk_markdown(md, max_chars, overlap)` คืน `{"title", "headings", "chunks": [{"heading", "text"}]}`

### `rag/embedder.py`: `Embedder`

ครอบ `SentenceTransformer` ที่โหลดจาก path ในเครื่อง
- `encode_docs(texts)` และ `encode_query(text)` คืนเวกเตอร์ float32 ที่ normalize แล้ว (dot product = cosine similarity)
- รองรับ prefix สำหรับโมเดลตระกูล e5 (`query_prefix` / `doc_prefix`)

### `rag/store.py`: `VectorStore`

vector store ขนาดเล็กที่เก็บเป็นไฟล์ ค้นแบบ brute-force ด้วย numpy เหมาะกับเอกสารระดับหลักร้อยไฟล์
- เก็บ `files` + `file_emb` (1 แถวต่อไฟล์) และ `chunks` + `chunk_emb` (1 แถวต่อ chunk) โดยลำดับของ list ตรงกับลำดับแถวของ array
- `upsert_file()` ลบของเดิมชื่อเดียวกันแล้วเพิ่มใหม่ จากนั้นบันทึกทั้งชุด
- `remove_file()`, `clear()`, `chunk_file_index()` (array ที่บอกว่าแต่ละ chunk เป็นของไฟล์ไหน)
- ทุกการแก้ไขอยู่ภายใต้ `threading.RLock`

### `rag/llm.py`: `LocalLLM`

`make_llm(cfg)` คืน `LocalLLM` ซึ่งมี `load()` และ `chat(messages, max_tokens, temperature) -> str` (ตัด `<think>...</think>` ออก)

| method | การทำงาน |
|---|---|
| `load()` | สร้าง `vllm.LLM(model, quantization, dtype, gpu_memory_utilization, max_model_len, tensor_parallel_size, trust_remote_code, enforce_eager, seed, **extra)` + `AutoTokenizer` เก็บใน `MODEL_STATE` (โหลดครั้งเดียว ใช้ร่วมกันทุก instance) |
| `chat()` | เรียก `load()` ถ้ายังไม่โหลด แล้วเรียก `MODEL_STATE["llm"].chat(messages, SamplingParams(...))` ภายใต้ lock เพราะ `vllm.LLM` ไม่ thread-safe |

`_prepare_vllm_env()` ทำก่อนโหลด vLLM:
- เพิ่ม `nvidia/cu*/lib` ของ venv เข้า `LD_LIBRARY_PATH` เพื่อให้ process ลูก (NVRTC compiler ของ humming) หา `libnvrtc-builtins.so` เจอ
- ตั้ง `VLLM_ENABLE_V1_MULTIPROCESSING=0` (ตาม `llm.multiprocessing: false`) ให้ engine อยู่ใน process เดียวกัน ไม่ spawn process ใหม่

---

## ข้อมูลที่เก็บบน disk

| path | เนื้อหา | commit? |
|---|---|---|
| `data/docs/*.md` | ต้นฉบับเอกสาร (ชื่อไฟล์ = ชื่องาน) | เฉพาะ `app_usage_guide.md` |
| `data/index/files.json` | metadata ต่อไฟล์ `{name, title, headings, n_chunks, updated}` | ไม่ |
| `data/index/file_emb.npy` | เวกเตอร์ file profile `[n_files, dim]` | ไม่ |
| `data/index/chunks.json` | `[{file, heading, text}]` | ไม่ |
| `data/index/chunk_emb.npy` | เวกเตอร์ chunk `[n_chunks, dim]` | ไม่ |

| `logs/YYYY-MM-DD.log` | log ของวันนั้น (app, backend/uvicorn, vLLM, RAG) | ไม่ |

index ทั้งหมดสร้างใหม่ได้จาก `data/docs` เสมอ (`python cli.py reindex`)

---

## การทำงานของโหมดถามตอบ (สรุป)

0. **เขียนคำถามใหม่ (chat memory)**: ถ้ามีประวัติแชต ให้ LLM ดูบทสนทนาล่าสุดแล้วเขียนคำถามต่อเนื่องให้สมบูรณ์
   เช่น "แล้วถ้าจะลบล่ะ" → "ถ้าจะลบไฟล์ .md ที่อัปโหลดเข้าระบบทำยังไง" ขั้นต่อไปทั้งหมดใช้คำถามที่เขียนใหม่
1. **QC เบื้องต้น**: ถ้าคำถามสั้นเกินไป หรือยังไม่มีเอกสาร ตอบ `input ไม่ชัดเจน`
2. **คำนวณคะแนนด้วย embedding**: similarity ของคำถามกับ file profile และกับทุก chunk (ใช้ใน debug, ใช้กรองผู้สมัคร และใช้ในขั้น 4)
3. **เลือกไฟล์ (งาน)**: ตาม `retrieval.file_routing`
   - **`llm`** (ค่าเริ่มต้น): ส่งรายชื่อไฟล์ + title + หัวข้อให้ LLM
     - LLM ตอบเลขไฟล์ ใช้ไฟล์นั้น
     - ตอบ `NONE` แปลว่าไม่พบงานที่เกี่ยวข้อง
     - ตอบ `UNCLEAR` แปลว่ากำกวม และแสดงรายชื่องานที่อาจเกี่ยวข้อง
     - เรียก LLM ไม่ได้ จะ fallback ไปใช้ embedding
   - **`embedding`**: ถ้าพิมพ์ชื่อไฟล์หรือ title ในคำถาม ใช้ไฟล์นั้นเลย ถ้าไม่ได้พิมพ์:
     - คะแนน = `w × sim(คำถาม, profile)` + `(1-w) × sim(คำถาม, chunk ที่ใกล้สุดในไฟล์)`
     - อันดับ 1 ต่ำกว่า `file_min_score` ตอบ `input ไม่ชัดเจน`
     - อันดับ 1 กับ 2 ห่างกันน้อยกว่า `file_ambiguity_margin` ให้ LLM ช่วยเลือก
4. **ค้น chunk ในไฟล์ที่เลือก** top-k ถ้าคะแนนสูงสุดต่ำกว่า `chunk_min_score` ตอบ `input ไม่ชัดเจน`
   (ถ้าไฟล์ถูกเลือกโดย LLM หรือพิมพ์ชื่อไฟล์ไว้ เกณฑ์ลดเหลือ 80%)
5. **LLM ตอบจาก context เท่านั้น** ถ้าข้อมูลไม่พอ LLM จะตอบ `UNCLEAR` และระบบตอบ `input ไม่ชัดเจน`

แต่ละคำถามเรียก LLM 2 ครั้ง (เลือกไฟล์ + ตอบ) และเพิ่มอีก 1 ครั้งเมื่อมีประวัติแชต (เขียนคำถามใหม่) ประวัติแชตอยู่ในหน้าเว็บเท่านั้น ไม่ได้บันทึกลง disk รายละเอียดทั้งหมดดูที่ [docs/FLOW.md](docs/FLOW.md)

---

## config.yaml

| กลุ่ม | ค่าสำคัญ | หมายเหตุ |
|---|---|---|
| `llm` | `model_path`, `temperature`, `max_tokens`, `dtype`, `quantization`, `gpu_memory_utilization`, `max_model_len`, `tensor_parallel_size`, `trust_remote_code`, `enforce_eager`, `seed`, `multiprocessing`, `extra` | `seed` ใช้ทั้งกับ engine และ `SamplingParams` ทำให้คำถามเดิมได้คำตอบเดิม (null = สุ่ม) ส่วนใหญ่เป็น argument ของ `vllm.LLM` `gpu_memory_utilization` คือสัดส่วนของ GPU memory ทั้งหมด ต้องไม่เกินที่ว่างอยู่ |
| `embedding` | `model_path`, `device`, `batch_size`, `query_prefix`, `doc_prefix` | เปลี่ยนโมเดลแล้วต้อง reindex |
| `storage` | `docs_dir`, `index_dir` | path relative อิงจาก root โปรเจ็กต์ |
| `chunking` | `max_chars`, `overlap` | เปลี่ยนแล้วต้อง reindex |
| `retrieval` | `top_k`, `file_routing`, `llm_router_max_files`, `llm_router_headings`, `file_profile_weight` | `file_routing`: `llm` \| `embedding` |
| `qc` | `min_question_chars`, `file_min_score`, `file_ambiguity_margin`, `chunk_min_score`, `use_llm_router`, `show_reason` | ดูหัวข้อปรับจูน |
| – | `unclear_message` | ข้อความเมื่อไม่ชัดเจน |
| `memory` | `enabled`, `max_turns`, `max_chars_per_message`, `show_rewritten` | ถามต่อเนื่อง (เขียนคำถามใหม่จากประวัติแชต) |
| `frontend` | `host`, `port`, `backend_url`, `request_timeout` | หน้าเว็บ Gradio `backend_url` ว่าง = `http://127.0.0.1:<backend.port>` |
| `backend` | `host`, `port` | REST API `host: "0.0.0.0"` = ให้เครื่องอื่นเรียกได้ |
| `logging` | `dir`, `retention_days`, `level` | ไฟล์ log รายวัน `dir` ว่าง = ไม่เขียนไฟล์ |

---

## ปรับจูน threshold

ค่าคะแนนขึ้นกับ embedding model ที่ใช้ ให้ลองถามแล้วเปิด **"รายละเอียด (debug)"** ในหน้าถามตอบ
(หรือ `cli.py ask ... --debug`) เพื่อดู `file_ranking`, `llm_router` และ `top_chunk_score` แล้วปรับใน `config.yaml`:

| ค่า | ถ้าตอบ "input ไม่ชัดเจน" บ่อยเกินไป | ถ้าตอบมั่ว/ตอบผิดไฟล์ |
|---|---|---|
| `chunk_min_score` | ลดลง | เพิ่มขึ้น |
| `file_min_score` (โหมด embedding) | ลดลง | เพิ่มขึ้น |
| `file_ambiguity_margin` (โหมด embedding) | ลดลง | เพิ่มขึ้น |

ในโหมด `llm` ถ้าเลือกไฟล์ผิด ให้ดู `llm_router` ใน debug:
- `llm_choice` คือไฟล์ที่ LLM เลือก ส่วน `overridden: true` แปลว่าตัวกันพลาดเปลี่ยนเป็นอันดับ 1 ของ embedding
- ปรับ `llm_router_override_margin` (ลด = เชื่อ embedding มากขึ้น, 0 = เชื่อ LLM เสมอ)
- เพิ่ม `llm_router_headings` / `llm_router_snippet_chars` / `llm_router_evidence_chars` ให้ LLM เห็นข้อมูลมากขึ้น หรือปรับ `ROUTER_SYSTEM`
- เอกสารที่หัวข้อไม่สื่อความหมาย (เช่น `PROFILE`) ควรเขียนบรรทัดแรกใต้หัวข้อให้บอกว่างานนั้นคืออะไร เพราะ LLM เห็นบรรทัดนี้

ถ้าเปลี่ยน embedding model หรือขนาด chunk ให้กด **Reindex ทั้งหมด** (หรือ `python cli.py reindex`)

---

## แนวทางแก้ไข / ต่อยอดโค้ด

| ต้องการ | แก้ที่ |
|---|---|
| เปลี่ยน LLM | `llm.model_path` (และ `llm.*` ถ้าต้องปรับ memory/context/quantization) |
| เปลี่ยน embedding model | `embedding.model_path` แล้ว reindex |
| ปรับวิธีตอบ / ภาษา / รูปแบบคำตอบ | `ANSWER_SYSTEM` ใน `rag/pipeline.py` |
| ปรับวิธีเลือกไฟล์ | `ROUTER_SYSTEM` และ `_llm_route()` ใน `rag/pipeline.py` |
| เปลี่ยนวิธีแบ่ง chunk | `rag/chunker.py` (ต้องคืนรูปแบบ `{"title", "headings", "chunks"}` เหมือนเดิม) |
| เปลี่ยน vector store (เช่น FAISS / Qdrant) | เขียน class ใหม่ให้มี interface เดียวกับ `VectorStore` (`files`, `chunks`, `file_emb`, `chunk_emb`, `lock`, `upsert_file`, `remove_file`, `clear`, `chunk_file_index`, `dim`) |
| เพิ่ม REST API | สร้าง `RAGService(load_config())` แล้วเรียก `ingest` / `ask` / `delete` จาก FastAPI ได้เลย |
| ปรับการตีความคำถามต่อเนื่อง | `REWRITE_SYSTEM` ใน `rag/pipeline.py` และ `memory.*` ใน config |
| เก็บประวัติแชตถาวร / แยกผู้ใช้ | ตอนนี้ประวัติอยู่ใน state ของ Gradio ต้องเพิ่มที่เก็บ (เช่น SQLite) และระบบ login |

---

## แก้ปัญหาที่พบบ่อย

| อาการ | สาเหตุ / วิธีแก้ |
|---|---|
| app ล้มตอนโหลดโมเดล | ดู traceback ใน terminal ที่รัน `app.py` หรือใน `logs/<วันนี้>.log` |
| `backend start ไม่สำเร็จ` | port ของ backend ถูกใช้อยู่ เปลี่ยน `backend.port` หรือปิดโปรแกรมที่ใช้ port นั้น |
| หน้าเว็บขึ้น `เชื่อมต่อ backend (...) ไม่ได้` | backend ไม่ได้รัน หรือ `frontend.backend_url` ผิด |
| `Free memory on device ... is less than desired GPU memory utilization` | GPU memory ว่างไม่พอ ให้ลด `llm.gpu_memory_utilization` หรือ `max_model_len` |
| `AmbiguousGlobalPerLayerAttributeError: 'head_dim'` | transformers ใหม่เกินไป `pip install transformers==5.12.1` |
| `nvrtc: error: failed to open libnvrtc-builtins.so.13.0` | โหลด vLLM โดยไม่ผ่าน `rag/llm.py` เลยไม่มี `LD_LIBRARY_PATH` ให้ export `LD_LIBRARY_PATH=venv/lib/python3.10/site-packages/nvidia/cu13/lib` |
| log เตือน `index dim X != embedding dim Y` | เปลี่ยน embedding model แล้วแต่ยังไม่ reindex |
| ตอบ "input ไม่ชัดเจน" บ่อย | เปิด debug ดูว่าตกที่ขั้นไหน แล้วดู[ปรับจูน threshold](#ปรับจูน-threshold) |
