# Flow การทำงานของ DevOps RAG Chatbot

เอกสารนี้อธิบายว่าโปรเจ็กต์ทำงานอย่างไรตั้งแต่สั่ง `python app.py` จนตอบคำถามได้ ไล่ตามลำดับที่โค้ดทำงานจริง
พร้อมบอกว่าแต่ละขั้นอยู่ในไฟล์ไหน และควบคุมด้วยค่าใดใน `config.yaml`

## สารบัญ

1. [ภาพรวม](#1-ภาพรวม)
2. [ส่วนประกอบและไฟล์](#2-ส่วนประกอบและไฟล์)
3. [Flow ตอนเปิด app](#3-flow-ตอนเปิด-app)
4. [Flow การเพิ่มข้อมูล (ingest)](#4-flow-การเพิ่มข้อมูล-ingest)
5. [Flow การถามตอบ](#5-flow-การถามตอบ)
6. [Flow การลบ / Reindex](#6-flow-การลบ--reindex)
7. [Flow ตอนปิด app](#7-flow-ตอนปิด-app)
8. [รูปแบบข้อมูลที่เก็บ](#8-รูปแบบข้อมูลที่เก็บ)
9. [สรุปกรณีที่ตอบ "input ไม่ชัดเจน"](#9-สรุปกรณีที่ตอบ-input-ไม่ชัดเจน)
10. [ค่า config ที่เกี่ยวข้อง](#10-ค่า-config-ที่เกี่ยวข้อง)

---

## 1. ภาพรวม

ระบบเป็น RAG (Retrieval-Augmented Generation) ที่ตอบคำถามจากเอกสาร `.md` โดยถือว่า **1 ไฟล์ = 1 งาน**
แนวคิดหลักคือ **เลือกไฟล์ก่อน แล้วค่อยค้นเนื้อหาในไฟล์นั้น** เพื่อไม่ให้คำตอบปนข้อมูลจากหลายงาน

```mermaid
flowchart LR
    U[ผู้ใช้] -->|อัปโหลด .md| ING[Ingest<br/>แบ่ง chunk + embedding]
    ING --> IDX[(Index<br/>data/index)]
    U -->|ถามคำถาม| R[1. LLM เลือกไฟล์]
    IDX --> R
    R --> S[2. ค้น chunk ในไฟล์นั้น<br/>ด้วย embedding]
    S --> G[3. LLM ตอบจาก context]
    G -->|คำตอบ + อ้างอิง| U
```

มีโมเดล 2 ตัวทำงานร่วมกัน:

| โมเดล | ใช้ทำอะไร | รันที่ไหน |
|---|---|---|
| **Embedding** (เช่น `bge-m3`) | แปลงข้อความเป็นเวกเตอร์ ใช้ค้น chunk ที่ใกล้กับคำถาม | โหลดใน process ของ `app.py` (sentence-transformers) |
| **LLM** (เช่น `gemma-4-E4B`) | เลือกไฟล์ที่คำถามหมายถึง และเขียนคำตอบ | `vllm.LLM(...)` ใน process เดียวกับ `app.py` |

---

## 2. ส่วนประกอบและไฟล์

```
app.py                 จุดเริ่มต้น: เปิด backend + frontend
backend.py             REST API (FastAPI) โหลด LLM + RAGService
frontend.py            หน้าเว็บ Gradio เรียก backend ผ่าน HTTP
cli.py                 ใช้งานผ่าน command line (ingest / ask / list / delete / reindex)
config.yaml            ค่าตั้งทั้งหมด
rag/
  config.py            โหลด config.yaml + แปลง path relative ให้อิงจาก root โปรเจ็กต์
  pipeline.py          RAGService: ingest, เลือกไฟล์, QC, สร้างคำตอบ (หัวใจของระบบ)
  chunker.py           แบ่ง markdown ตามหัวข้อ
  embedder.py          embedding model
  store.py             vector store (numpy + json)
  llm.py               LocalLLM: โหลดโมเดลด้วย vllm.LLM ใน process (MODEL_STATE)
data/
  docs/                ไฟล์ .md ทั้งหมด (มีคู่มือ app_usage_guide.md มาให้ ไฟล์อื่นอยู่ใน .gitignore)
  index/               index (เวกเตอร์ + metadata) ไม่ commit สร้างใหม่ได้เสมอ
```

ความสัมพันธ์ของ class:

```mermaid
flowchart TD
    APP[app.py] --> BE[backend.py<br/>FastAPI]
    APP --> FE[frontend.py<br/>Gradio]
    FE -- HTTP --> BE
    BE --> SVC
    CLI[cli.py] --> CFG[config.load_config]
    CLI --> SVC[RAGService]
    SVC --> CH[chunk_markdown]
    SVC --> EMB[Embedder]
    SVC --> ST[VectorStore]
    SVC --> LLM[make_llm]
    LLM --> LOC[LocalLLM<br/>vllm.LLM ใน MODEL_STATE]
```

---

## 3. Flow ตอนเปิด app

คำสั่ง: `venv/bin/python app.py`

```mermaid
sequenceDiagram
    participant A as app.py
    participant L as LocalLLM
    participant S as RAGService
    A->>A: load_config()
    A->>L: make_llm(cfg).load()
    L->>L: _prepare_vllm_env() (LD_LIBRARY_PATH, ปิด multiprocessing)
    L->>L: vllm.LLM(...) + AutoTokenizer -> MODEL_STATE
    A->>S: RAGService(cfg)
    S->>S: โหลด VectorStore จาก data/index
    S->>S: โหลด Embedder
    S->>S: make_llm() (ใช้โมเดลใน MODEL_STATE)
    S->>S: _sync_docs()
    A->>A: backend: uvicorn ใน thread ที่ backend.host:backend.port
    A->>A: frontend: Gradio demo.launch() ที่ frontend.host:frontend.port
```

รายละเอียดทีละขั้น:

1. **โหลด config** (`rag/config.py`): อ่าน `config.yaml` (หรือ path ใน env `RAG_CONFIG`)
   แล้วแปลง path relative (`docs_dir`, `index_dir`) ให้อิงจาก root ของโปรเจ็กต์
2. **โหลด LLM** (`rag/llm.py` → `LocalLLM.load()`)
   - เช็กว่า `llm.model_path` มีอยู่จริง
   - `_prepare_vllm_env()`:
     - เพิ่ม `nvidia/cu*/lib` ของ venv เข้า `LD_LIBRARY_PATH` เพื่อให้ process ลูกที่ JIT compile kernel ด้วย NVRTC หา `libnvrtc-builtins.so` เจอ
     - ตั้ง `VLLM_ENABLE_V1_MULTIPROCESSING=0` (`llm.multiprocessing: false`) ให้ engine อยู่ใน process เดียวกัน
   - สร้าง `vllm.LLM(model, quantization, dtype, gpu_memory_utilization, max_model_len, tensor_parallel_size, trust_remote_code, enforce_eager, seed, **extra)` จาก `llm.*`
     และ `AutoTokenizer` แล้วเก็บใน `MODEL_STATE` (ระดับ module โหลดครั้งเดียว ใช้ร่วมกันทุก instance)
   - **โหลด LLM ก่อน embedder** เพราะ vLLM จอง GPU memory ตามสัดส่วน `gpu_memory_utilization` ของ GPU ทั้งหมด ถ้าโหลด embedder ก่อนอาจทำให้ memory ว่างไม่พอ
3. **สร้าง RAGService** (`rag/pipeline.py`)
   - สร้างโฟลเดอร์ `data/docs` ถ้ายังไม่มี
   - โหลด `VectorStore` จาก `data/index` (`files.json`, `chunks.json`, `*.npy`)
   - โหลด embedding model จาก `embedding.model_path` บน `embedding.device`
   - สร้าง LLM ผ่าน `make_llm()` ซึ่งใช้โมเดลที่โหลดไว้แล้วใน `MODEL_STATE` (ถ้ายังไม่ได้โหลด เช่น ใน CLI จะโหลดตอนเรียก `chat` ครั้งแรก)
   - ถ้ามิติของเวกเตอร์ใน index ไม่ตรงกับ embedding model จะเตือนให้ reindex
4. **Sync เอกสาร** (`_sync_docs`): ไฟล์ `.md` ใน `data/docs/` ที่ยังไม่อยู่ใน index จะถูก index อัตโนมัติ (ขั้น 4.1–4.2)
   เช่น `app_usage_guide.md` ที่มากับ repo ตอน clone ใหม่ (เพราะ `data/index/` ไม่ได้ commit) หรือไฟล์ที่คัดลอกเข้าโฟลเดอร์เอง
5. **เปิด backend** (`backend.py`) uvicorn รัน FastAPI ใน background thread ที่ `backend.host:backend.port` (ค่าเริ่มต้น http://127.0.0.1:8000) แล้ว `app.py` รอจน server พร้อม
6. **เปิด frontend** (`frontend.py`) Gradio มี 2 แท็บ (ถามตอบ / เพิ่มข้อมูล) ที่ `frontend.host:frontend.port` (ค่าเริ่มต้น http://127.0.0.1:7860)
   frontend ไม่โหลดโมเดล ทุกการกระทำส่งเป็น HTTP ไปที่ backend (`frontend.backend_url`)
   เปิด `python app.py --only backend` / `--only frontend` เพื่อแยกรันได้

---

## 4. Flow การเพิ่มข้อมูล (ingest)

จุดเริ่ม: แท็บ **📥 เพิ่มข้อมูล** → ปุ่ม **เพิ่มข้อมูล** (`app.upload`) หรือ `python cli.py ingest ...`
หน้าเว็บส่งไฟล์ไปที่ `POST /documents` ของ backend (พร้อม `name` ถ้าผู้ใช้ตั้งชื่อ) ส่วน CLI เรียกตรง
ทั้งสองทางจบที่ `RAGService.ingest(filename, content, name=None)`
ถ้ามี `name` ระบบใช้ชื่อนั้นแทนชื่อไฟล์ โดยผ่าน `normalize_doc_name` (ตัด path, เว้นวรรค → `_`, ตัดอักขระพิเศษ, เติม `.md`)

```mermaid
flowchart TD
    A[ไฟล์ .md] --> B{นามสกุล .md?}
    B -- ไม่ใช่ --> X1[❌ รองรับเฉพาะ .md]
    B -- ใช่ --> C{decode UTF-8 ได้?}
    C -- ไม่ได้ --> X2[❌ ต้องเป็น UTF-8]
    C -- ได้ --> D{ไฟล์ว่าง?}
    D -- ว่าง --> X3[❌ ไฟล์ว่าง]
    D -- ไม่ว่าง --> E[บันทึกลง data/docs/ชื่อไฟล์<br/>ชื่อซ้ำ = เขียนทับ]
    E --> F[chunk_markdown]
    F --> G[สร้าง file profile + chunk texts]
    G --> H[Embedder.encode_docs]
    H --> I[VectorStore.upsert_file<br/>ลบของเดิมชื่อเดียวกัน แล้วเพิ่มใหม่]
    I --> J[บันทึก data/index]
    J --> K[✅ เพิ่มแล้ว N chunks]
```

### 4.1 การแบ่ง chunk (`rag/chunker.py`)

1. **อ่านโครงสร้างหัวข้อ** (`parse_markdown`)
   - บรรทัดที่ขึ้นต้นด้วย `#`–`######` ถือเป็นหัวข้อ ยกเว้นบรรทัดที่อยู่ใน code block (```` ``` ```` หรือ `~~~`)
   - ทำความสะอาดข้อความหัวข้อ (`clean_heading`) ตัด `*`, `` ` ``, `\#` ที่มักติดมากับไฟล์ export จาก Google Docs / Word เช่น `***\# PROFILE***` → `PROFILE` และข้ามหัวข้อว่าง
   - **title** = H1 เมื่อเอกสารมี H1 อันเดียว ถ้ามี H1 หลายอัน (ไฟล์รวมหลายงาน) หรือไม่มี H1 จะใช้ชื่อไฟล์แทน เช่น `TechProd_Task.md` → `TechProd Task`
   - เก็บ `sections`: หัวข้อ + บรรทัดแรกของเนื้อหา ใช้ส่งให้ LLM ตอนเลือกไฟล์
   - เนื้อหาใต้แต่ละหัวข้อเป็น 1 section และเก็บ **heading path** ไว้ เช่น `Deploy Web App > ขั้นตอน > Build`
2. **ตัด section ที่ยาวเกิน** (`_split_long`)
   - ถ้า section ยาวไม่เกิน `chunking.max_chars` (1200 ตัวอักษร) ใช้ทั้ง section เป็น 1 chunk
   - ถ้ายาวกว่า จะรวมย่อหน้าเข้าด้วยกันจนเกือบเต็ม `max_chars` แล้วตัด โดยให้ chunk ถัดไปมีข้อความซ้อนท้ายของ chunk ก่อนหน้า `chunking.overlap` (150) ตัวอักษร
   - ย่อหน้าเดียวที่ยาวเกิน `max_chars` จะถูกตัดตามจำนวนตัวอักษรตรง ๆ
3. ถ้าเอกสารมีแต่หัวข้อ ไม่มีเนื้อหา จะใช้ทั้งไฟล์ (ไม่เกิน `max_chars`) เป็น 1 chunk

### 4.2 การสร้างเวกเตอร์ (`RAGService._index`)

แต่ละไฟล์สร้างเวกเตอร์ 2 ประเภท:

| ประเภท | ข้อความที่นำไป embed | ใช้ทำอะไร |
|---|---|---|
| **File profile** (1 ต่อไฟล์) | `งาน: <ชื่อไฟล์>` + title + หัวข้อ 40 อันแรก + 400 ตัวอักษรแรกของ chunk แรก | ใช้ในโหมดเลือกไฟล์ด้วย embedding และใช้กรองไฟล์ก่อนส่งให้ LLM เมื่อมีไฟล์จำนวนมาก |
| **Chunk** (หลายอันต่อไฟล์) | `[<ชื่อไฟล์>] <title>` + heading path + เนื้อหา chunk | ใช้ค้นเนื้อหาที่ตอบคำถาม |

ใส่ชื่อไฟล์และ title ไว้ในข้อความของทุก chunk เพื่อให้เวกเตอร์ของ chunk รู้บริบทว่าเป็นของงานไหน

เวกเตอร์ทุกตัวถูก normalize แล้ว ค่า similarity จึงเท่ากับ dot product (cosine similarity)

metadata ที่เก็บต่อไฟล์: `name`, `title`, `headings` (ไม่เกิน 40), `n_chunks`, `updated`

---

## 5. Flow การถามตอบ

จุดเริ่ม: แท็บ **💬 ถามตอบ** → พิมพ์คำถามแล้วกด Enter หรือ **ส่ง** (`app.ask`) หรือ `python cli.py ask "..."`
ทั้งสองทางเรียก `RAGService.ask(question, history)` (CLI ไม่มี history)

```mermaid
flowchart TD
    Q0[คำถาม + ประวัติแชต] --> RW{มีประวัติแชต?}
    RW -- มี --> RW2[LLM เขียนคำถามใหม่ให้สมบูรณ์]
    RW -- ไม่มี --> Q
    RW2 --> Q
    Q[คำถาม] --> Q1{ยาว >= min_question_chars?}
    Q1 -- ไม่ --> U1[input ไม่ชัดเจน<br/>คำถามสั้นเกินไป]
    Q1 -- ใช่ --> Q2{มีเอกสารในระบบ?}
    Q2 -- ไม่มี --> U2[input ไม่ชัดเจน<br/>ยังไม่มีข้อมูล]
    Q2 -- มี --> E[embed คำถาม<br/>+ คำนวณคะแนนไฟล์/chunk]
    E --> M{file_routing}
    M -- llm --> L[LLM router<br/>ส่งรายชื่อไฟล์ + หัวข้อ]
    L -- เลขไฟล์ --> F[ได้ไฟล์]
    L -- NONE --> U3[input ไม่ชัดเจน<br/>ไม่พบงานที่เกี่ยวข้อง]
    L -- UNCLEAR --> U4[input ไม่ชัดเจน<br/>คำถามกำกวม + งานที่อาจเกี่ยวข้อง]
    L -- เรียก LLM ไม่ได้ --> EM
    M -- embedding --> EM[เลือกไฟล์ด้วย embedding<br/>ดูข้อ 5.3]
    EM --> F
    F --> C[ค้น top_k chunk ในไฟล์นั้น]
    C --> C1{คะแนน chunk สูงสุด >= เกณฑ์?}
    C1 -- ไม่ --> U5[input ไม่ชัดเจน<br/>ไม่พบข้อมูลในงานนี้]
    C1 -- ใช่ --> G[LLM ตอบจาก CONTEXT]
    G -- เรียกไม่สำเร็จ --> ER[เรียก LLM ไม่สำเร็จ: ...]
    G -- UNCLEAR --> U6[input ไม่ชัดเจน<br/>ข้อมูลไม่เพียงพอ]
    G -- คำตอบ --> OK[คำตอบ + 📄 อ้างอิงไฟล์/หัวข้อ]
```

### 5.0 เขียนคำถามใหม่จากประวัติแชต (chat memory)

ทำเฉพาะเมื่อมี `history` และ `memory.enabled: true` (`RAGService.ask` → `_rewrite_question`)

1. เอาข้อความ `memory.max_turns` (3) รอบล่าสุดจากประวัติแชต
   - ตัดส่วน `📄 อ้างอิง` ที่ UI ต่อท้ายคำตอบออก
   - ตัดแต่ละข้อความให้ไม่เกิน `memory.max_chars_per_message` (500) ตัวอักษร
2. ส่งให้ LLM โดยใช้ system prompt `REWRITE_SYSTEM` (`temperature=0`, `max_tokens=128`):
   ```
   บทสนทนาก่อนหน้า:
   ผู้ใช้: อัปโหลดไฟล์ md เข้าระบบยังไง
   ผู้ช่วย: 1. ไปที่แท็บ 📥 เพิ่มข้อมูล ...

   คำถามล่าสุด: แล้วถ้าจะลบล่ะ
   คำถามที่เขียนใหม่:
   ```
3. LLM ตอบเป็นคำถามที่สมบูรณ์ เช่น "แล้วถ้าจะลบไฟล์ .md ที่อัปโหลดเข้าระบบยังไง"
   - ถ้าคำถามสมบูรณ์อยู่แล้ว หรือเปลี่ยนไปถามเรื่องใหม่ LLM จะตอบคำถามเดิมกลับมา
   - ถ้าคำตอบต่างจากคำถามเดิมแค่ตัวพิมพ์ ช่องว่าง หรือเครื่องหมายวรรคตอน ถือว่าไม่ได้เขียนใหม่
   - ถ้าเรียก LLM ไม่ได้ ใช้คำถามเดิม
4. ขั้น 5.1–5.5 ทั้งหมดใช้คำถามที่เขียนใหม่ debug จะมี `original_question`, `rewritten_question`, `rewritten`
5. ถ้า `memory.show_rewritten: true` และคำถามถูกเขียนใหม่ แชตจะแสดง "🔎 ตีความคำถามว่า: ..." เหนือคำตอบ

ประวัติแชตอยู่ใน state ของ Gradio (ในเบราว์เซอร์) เท่านั้น หายเมื่อ refresh หรือกด "ล้างแชท" และไม่ได้บันทึกลง disk

### 5.1 QC เบื้องต้น

- ถ้าคำถาม (หลัง strip) สั้นกว่า `qc.min_question_chars` (4) จะตอบ "คำถามสั้นเกินไป"
- ถ้ายังไม่มีเอกสารในระบบเลย จะตอบ "ยังไม่มีข้อมูลในระบบ"
- จากนั้นคัดลอก snapshot ของ index ภายใต้ lock เพื่อไม่ให้ชนกับการอัปโหลดที่อาจเกิดพร้อมกัน

### 5.2 คำนวณคะแนนด้วย embedding (ทำทุกครั้ง)

1. `qv` = embed คำถาม
2. `profile_s` = similarity ของคำถามกับ file profile ของทุกไฟล์
3. `chunk_s` = similarity ของคำถามกับทุก chunk
4. `best_chunk` = คะแนน chunk สูงสุดของแต่ละไฟล์
5. `file_s = w × profile_s + (1 − w) × best_chunk` โดย `w = retrieval.file_profile_weight` (0.5)
6. เรียงไฟล์ตาม `file_s` จากมากไปน้อย แล้วเก็บ 5 อันดับแรกไว้ใน debug (`file_ranking`)
7. หา **explicit mention** (`_explicit_files`): ไฟล์ที่ชื่อไฟล์หรือ title ปรากฏในคำถาม โดยเทียบหลัง normalize (ตัวพิมพ์เล็ก ตัด `.md` แปลง `_ - . /` เป็นช่องว่าง)
   - นับเป็น mention ถ้าข้อความตรงกันทั้งก้อน (ไม่สนช่องว่าง) หรือมีคำยาว ≥ 3 ตัวอักษรตรงกันอย่างน้อย 75%

ใน**โหมด llm** คะแนนเหล่านี้ใช้แค่กรองผู้สมัครเมื่อมีไฟล์มาก แสดงใน debug และใช้ค้น chunk ในข้อ 5.4 ตัวที่ตัดสินว่าเลือกไฟล์ไหนคือ LLM

### 5.3 เลือกไฟล์ (file routing)

#### โหมด `llm` (ค่าเริ่มต้น: `retrieval.file_routing: "llm"`)

1. **ผู้สมัคร** = ไฟล์ `llm_router_max_files` (8) อันดับแรกตาม `file_s` รวมกับไฟล์ที่ถูก mention ในคำถาม เรียงตามคะแนน embedding
   (จำกัดจำนวนไว้เพราะแต่ละไฟล์ส่งข้อมูลค่อนข้างยาว ถ้ามากไป prompt จะเกิน `llm.max_model_len`)
2. สร้าง prompt (`_llm_route`) โดย system prompt คือ `ROUTER_SYSTEM` แต่ละไฟล์ส่งข้อมูล 3 ส่วน:
   - ชื่อไฟล์ | title
   - หัวข้อไม่เกิน `llm_router_headings` (15) อัน พร้อมบรรทัดแรกของเนื้อหาใต้หัวข้อ (`llm_router_snippet_chars` = 80 ตัวอักษร) จาก `sections` ที่เก็บไว้ตอน index
   - **ส่วนที่ใกล้คำถามที่สุด**: chunk ที่ได้คะแนนสูงสุดในไฟล์นั้น (`llm_router_evidence_chars` = 300 ตัวอักษร)
   ```
   เอกสาร:
   1. TechProd_Task.md | TechProd Task
      หัวข้อ: PROFILE (User แจ้ง Map/ผูก ข้อมูล DXT360 Analytics เข้า Adept ระบบ Essential); UPDATE LABEL (...); ...
      ส่วนที่ใกล้คำถามที่สุด: [PROFILE] User แจ้ง Map/ผูก ข้อมูล DXT360 Analytics เข้า Adept ระบบ Essential 1. Map User ...

   2. MM2_docs.md | Essential Export Tools
      ...

   คำถาม: tech prod มีงานเกี่ยวกับเชื่อม adept กับ essential ฉันควรเริ่มจากอะไร
   คำตอบ:
   ```
   หลักฐาน 2 ส่วนหลังสำคัญมาก เพราะหัวข้ออย่าง "PROFILE" ไม่ได้บอกว่างานเกี่ยวกับอะไร ถ้าส่งแค่หัวข้อ LLM จะเลือกจากคำที่ตรงกับ title ของไฟล์อื่นแทน
   เรียกด้วย `temperature=0`, `max_tokens=16`
3. แปลผลคำตอบของ LLM:

   | LLM ตอบ | ผลลัพธ์ | debug |
   |---|---|---|
   | เลขที่อยู่ในช่วงของรายการ | ใช้ไฟล์นั้น (ผ่านตัวกันพลาดด้านล่าง) | `route: "llm"`, `verdict: "ok"`, `llm_choice` |
   | มีคำว่า `NONE` | input ไม่ชัดเจน: ไม่พบงานที่เกี่ยวข้อง | `verdict: "none"` |
   | `UNCLEAR` หรือคำตอบอ่านไม่ออก | input ไม่ชัดเจน: คำถามกำกวม พร้อมรายชื่องานที่อาจเกี่ยวข้อง (ไฟล์ที่ถูก mention หรือ 3 อันดับแรกตาม embedding) | `verdict: "unclear"` |
   | เรียก LLM ไม่ได้ (exception) | **fallback** ไปใช้โหมด embedding ด้านล่าง | `verdict: "error"` |

4. **ตัวกันพลาด (override guard)**: ถ้าไฟล์ที่ LLM เลือก
   - ไม่ใช่อันดับ 1 ตาม embedding
   - คำถามไม่ได้เอ่ยชื่อไฟล์นั้น
   - และคะแนนต่ำกว่าอันดับ 1 เกิน `llm_router_override_margin` (0.1)

   ระบบจะใช้อันดับ 1 ของ embedding แทน (`route: "llm_overridden_by_similarity"`, `llm_router.overridden: true`)
   เพราะ LLM ขนาดเล็กบางครั้งเลือกตามคำที่ตรงกับ title ของไฟล์อื่น ทั้งที่ embedding บอกชัดว่าไฟล์อื่นตรงกว่า ตั้งเป็น 0 ถ้าต้องการเชื่อ LLM เสมอ

#### โหมด `embedding` (หรือ fallback ตอนเรียก LLM ไม่ได้)

1. ถ้าคำถาม mention ไฟล์เดียว จะใช้ไฟล์นั้นเลย (`route: "explicit"`)
2. ถ้า mention หลายไฟล์ จะให้ LLM ช่วยเลือกจากไฟล์เหล่านั้น (ถ้า `qc.use_llm_router`) ถ้ายังเลือกไม่ได้จะตอบ "คำถามอ้างถึงหลายงาน"
3. ถ้าไม่มีการ mention:
   - ถ้า `file_s` อันดับ 1 ต่ำกว่า `qc.file_min_score` (0.45) จะตอบ "ไม่พบงานที่เกี่ยวข้อง"
   - ถ้ามีไฟล์ที่คะแนนห่างจากอันดับ 1 น้อยกว่า `qc.file_ambiguity_margin` (0.02) แปลว่ากำกวม จะให้ LLM ช่วยเลือก ถ้ายังเลือกไม่ได้จะตอบ "คำถามกำกวม"
   - ถ้าไม่เข้ากรณีข้างบน ใช้ไฟล์อันดับ 1 (`route: "similarity"`)

### 5.4 ค้น chunk ในไฟล์ที่เลือก

1. เอาเฉพาะ chunk ของไฟล์ที่เลือก แล้วเรียงตาม `chunk_s`
2. เก็บ `retrieval.top_k` (5) อันแรก
3. เทียบคะแนนสูงสุด (`top_chunk_score`) กับเกณฑ์:
   - เกณฑ์ปกติคือ `qc.chunk_min_score` (0.45)
   - ถ้าไฟล์ถูกเลือกโดย LLM หรือโดย explicit mention เกณฑ์จะลดลงเหลือ 80% (0.36) เพราะเชื่อได้ว่าเลือกไฟล์ถูก
   - ถ้าต่ำกว่าเกณฑ์จะตอบ "ไม่พบข้อมูลที่ตอบคำถามนี้ในงาน '<ไฟล์>'"

### 5.5 สร้างคำตอบด้วย LLM

1. ประกอบ prompt โดย system prompt คือ `ANSWER_SYSTEM` ซึ่งกำหนดให้ตอบจาก CONTEXT เท่านั้น ถ้าข้อมูลไม่พอให้ตอบ `UNCLEAR` ถ้าเป็นขั้นตอนให้ตอบเป็นข้อ ๆ และคง command ไว้ใน code block
2. ข้อความผู้ใช้เป็นแบบนี้:
   ```
   เอกสาร: <ไฟล์> (<title>)

   CONTEXT:
   [1] (<heading path>)
   <เนื้อหา chunk>

   [2] ...

   คำถาม: <คำถาม>
   ```
3. เรียก LLM ผ่าน `chat()`
   - `MODEL_STATE["llm"].chat(messages, SamplingParams(...))` ภายใต้ lock (`vllm.LLM` ไม่ thread-safe ส่วน Gradio รัน handler หลาย thread คำถามพร้อมกันจึงต่อคิวกัน)
   - ใช้ `llm.temperature` และ `llm.max_tokens`
   - ตัดส่วน `<think>...</think>` ออกจากคำตอบ (สำหรับโมเดลที่มี reasoning)
4. ผลลัพธ์:
   - ถ้า error จะได้ `status: "error"` และข้อความ "เรียก LLM ไม่สำเร็จ: ..."
   - ถ้าคำตอบว่างหรือขึ้นต้นด้วย `UNCLEAR` จะตอบ "ข้อมูลในงานนี้ไม่เพียงพอ"
   - ถ้าไม่เข้ากรณีข้างบน จะได้ `status: "ok"`

### 5.6 แสดงผลใน UI (`app.format_answer`)

- **ok**: คำตอบตามด้วย `📄 อ้างอิง: <ไฟล์> — <หัวข้อ 3 อันแรกที่ไม่ซ้ำ>`
- **unclear**: ข้อความจาก `unclear_message` ("input ไม่ชัดเจน")
  - ต่อท้ายด้วย `เหตุผล` ถ้า `qc.show_reason: true`
  - ต่อท้ายด้วย "งานที่อาจเกี่ยวข้อง" ถ้ามี
- แผง **รายละเอียด (debug)** แสดง `status`, `reason`, `file`, `file_ranking`, `explicit_mention`, `llm_router`, `route`, `chosen_file`, `top_chunk_score` และคะแนนของแต่ละ source

> แต่ละคำถามเรียก LLM 2 ครั้ง (เลือกไฟล์ + ตอบ) และเพิ่มอีก 1 ครั้งเมื่อมีประวัติแชต (ขั้น 5.0)
> ประวัติแชตใช้แค่ตีความคำถาม ไม่ได้ใส่ใน prompt ตอนตอบ

---

## 6. Flow การลบ / Reindex

**ลบไฟล์** (`RAGService.delete`): ปุ่ม **ลบ** หรือ `cli.py delete <ชื่อไฟล์>`
1. ลบ metadata, file profile และ chunk ทั้งหมดของไฟล์นั้นออกจาก index แล้วบันทึก
2. ลบไฟล์ใน `data/docs`

> ถ้าลบ `app_usage_guide.md` ไฟล์จะหายจาก disk ด้วย แต่เพราะไฟล์นี้อยู่ใน git จึงกู้คืนได้ด้วย `git checkout data/docs/app_usage_guide.md`

**Reindex ทั้งหมด** (`RAGService.reindex_all`): ปุ่ม **Reindex ทั้งหมด** หรือ `cli.py reindex`
1. ล้าง index ทั้งหมด
2. อ่านทุกไฟล์ `.md` ใน `data/docs` แล้วทำขั้น 4.1–4.2 ใหม่

ควรทำเมื่อ:
- เปลี่ยน embedding model
- เปลี่ยน `chunking.*`
- แก้ไฟล์ใน `data/docs` โดยตรง (ตอน start ระบบเช็กแค่ไฟล์ใหม่ ไม่ได้ดูว่าเนื้อหาไฟล์เดิมเปลี่ยนไหม)

---

## 7. Flow ตอนปิด app

- โมเดลอยู่ใน process ของ app เมื่อปิด app (Ctrl+C หรือ `kill <pid>`) GPU memory จะคืนพร้อม process ไม่ต้องปิดอะไรแยก

---

## 8. รูปแบบข้อมูลที่เก็บ

`data/index/` (`rag/store.py`) เขียนใหม่ทั้งชุดทุกครั้งที่มีการเปลี่ยนแปลง:

| ไฟล์ | เนื้อหา |
|---|---|
| `files.json` | list ของ metadata ไฟล์ `{name, title, headings, n_chunks, updated}` |
| `file_emb.npy` | เวกเตอร์ file profile ขนาด `[จำนวนไฟล์, dim]` เรียงตรงกับ `files.json` |
| `chunks.json` | list ของ `{file, heading, text}` |
| `chunk_emb.npy` | เวกเตอร์ chunk ขนาด `[จำนวน chunk, dim]` เรียงตรงกับ `chunks.json` |

- การค้นหาเป็น brute-force (matrix × vector) ด้วย numpy เหมาะกับเอกสารระดับหลักร้อยไฟล์
- ทุกการแก้ไข index ทำภายใต้ `threading.RLock` จึงปลอดภัยเมื่อมีหลายคำขอพร้อมกัน

---

## 9. สรุปกรณีที่ตอบ "input ไม่ชัดเจน"

| ขั้น | เงื่อนไข | เหตุผลที่แสดง | ค่าที่ปรับได้ |
|---|---|---|---|
| 5.1 | คำถามสั้นเกินไป | คำถามสั้นเกินไป | `qc.min_question_chars` |
| 5.1 | ไม่มีเอกสาร | ยังไม่มีข้อมูลในระบบ | – |
| 5.3 llm | LLM ตอบ `NONE` | ไม่พบงานที่เกี่ยวข้องกับคำถาม | prompt `ROUTER_SYSTEM` |
| 5.3 llm | LLM ตอบ `UNCLEAR` | คำถามกำกวม (+ งานที่อาจเกี่ยวข้อง) | prompt `ROUTER_SYSTEM` |
| 5.3 embedding | คะแนนไฟล์อันดับ 1 ต่ำ | ไม่พบงานที่เกี่ยวข้องกับคำถาม | `qc.file_min_score` |
| 5.3 embedding | อันดับ 1–2 คะแนนใกล้กัน | คำถามกำกวม | `qc.file_ambiguity_margin`, `qc.use_llm_router` |
| 5.4 | chunk ที่ดีที่สุดคะแนนต่ำ | ไม่พบข้อมูลที่ตอบคำถามนี้ในงาน ... | `qc.chunk_min_score` |
| 5.5 | LLM ตอบ `UNCLEAR` | ข้อมูลในงาน ... ไม่เพียงพอ | prompt `ANSWER_SYSTEM`, `retrieval.top_k` |

---

## 10. ค่า config ที่เกี่ยวข้อง

| กลุ่ม | ค่า | ใช้ในขั้น |
|---|---|---|
| `llm` | `model_path`, `temperature`, `max_tokens` | 3, 5.0, 5.3, 5.5 |
| `llm` (argument ของ `vllm.LLM`) | `dtype`, `quantization`, `gpu_memory_utilization`, `max_model_len`, `tensor_parallel_size`, `trust_remote_code`, `enforce_eager`, `seed`, `multiprocessing`, `extra` | 3 |
| `embedding` | `model_path`, `device`, `batch_size`, `query_prefix`, `doc_prefix` | 3, 4.2, 5.2 |
| `storage` | `docs_dir`, `index_dir` | 3, 4, 6, 8 |
| `chunking` | `max_chars`, `overlap` | 4.1 |
| `retrieval` | `top_k`, `file_routing`, `llm_router_max_files`, `llm_router_headings`, `file_profile_weight` | 5.2–5.4 |
| `qc` | `min_question_chars`, `file_min_score`, `file_ambiguity_margin`, `chunk_min_score`, `use_llm_router`, `show_reason` | 5.1–5.6 |
| – | `unclear_message` | 5.6 |
| `memory` | `enabled`, `max_turns`, `max_chars_per_message`, `show_rewritten` | 5.0 |
| `frontend` | `host`, `port`, `backend_url`, `request_timeout` | 3, 5.6 |
| `backend` | `host`, `port` | 3 |
| `logging` | `dir`, `retention_days`, `level` | ทุกขั้น (log รายวันใน `logs/`) |
