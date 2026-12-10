# DocMind AI

DocMind AI is a local document intelligence assistant for learning how an LLM and a Retrieval-Augmented Generation (RAG) pipeline work. Upload a PDF or UTF-8 TXT, ask a question, and inspect the vectors, ranked excerpts, model prompt, and timings. **Compare both** sends the same question through direct chat and RAG, in that order.

## Architecture

```mermaid
flowchart LR
    User --> React["React UI · Vite · port 5173"]
    React --> FastAPI["FastAPI · port 8000"]
    FastAPI --> Load["Validate and extract text"]
    Load --> Chunk["150-word windows · 30-word overlap"]
    Chunk --> Embed["MiniLM · 384-dimensional CPU vectors"]
    Embed --> Store["ChromaDB · persistent cosine index"]
    FastAPI --> Query["Embed question and retrieve top-k"]
    Query --> Embed
    Query --> Store
    Store --> Prompt["Filter and pack references"]
    Prompt --> Ollama["Ollama · Qwen 2.5 · port 11434"]
    FastAPI -->|Normal chat| Ollama
    Ollama --> FastAPI
```

### What happens on upload

1. FastAPI reads the multipart file and enforces a 20 MiB limit. The loader checks the extension and extracts selectable PDF text or decodes UTF-8.
2. The orchestrator checks a SHA-256 hash against the document index to block duplicate bytes, even under a different name. Original files use the hash as their local storage name.
3. The chunker moves a 150-word window in 120-word steps. It starts over at each page boundary. TXT has one logical page. Blank PDF pages count toward the page total.
4. MiniLM turns each chunk into a 384-number vector. The backend caches one model instance and encodes on CPU in batches of eight.
5. Chroma persists vectors, text, SHA-256 document IDs, filenames, page numbers, chunk IDs, and document statistics. The saved originals live in `data/uploads/` and the index in `data/chroma/`. Deleting a document removes both.

### What happens on a question

```mermaid
sequenceDiagram
    participant UI as React
    participant API as FastAPI
    participant MiniLM
    participant DB as ChromaDB
    participant LLM as Ollama
    UI->>API: Question and settings
    alt Normal LLM
        API->>LLM: User message
        LLM-->>API: Answer and token counts
    else RAG
        API->>MiniLM: Encode question
        MiniLM-->>API: 384-dimensional query
        API->>DB: Search by cosine distance
        DB-->>API: Top-k text, distances, and metadata
        alt At least one excerpt fits and passes similarity cutoff
            API->>LLM: System instructions and JSON question/excerpts
            LLM-->>API: Answer and token counts
        else Insufficient context
            Note over API: Return an insufficiency response locally
        end
    end
    API-->>UI: Answer, sources, and debug data
```

Each question is independent. The browser keeps the transcript in memory so you can compare prior turns. Chroma returns distance, and the retrieval service computes similarity as `1 - distance`. Retrieval defaults to three results. The prompt builder uses a 0.25 cosine similarity cutoff as a simple relevance heuristic. Scores measure how closely vectors align. The debug display shows all retrieved chunks. Source badges identify only chunks included in the prompt, including any whose excerpts were shortened.

The default 2,048-token window is shared by the prompt and answer. The builder conservatively counts UTF-8 bytes as an upper bound on Qwen content tokens, allows 128 tokens for Ollama chat framing, and reserves up to 256 tokens for the answer. This can leave usable space for longer passages or multilingual text. Ollama reports actual token counts after generation. The panel shows the exact messages sent, and Ollama applies its model-specific chat template internally.

## Technology choices

| Technology | Purpose |
| --- | --- |
| React and Vite | Components manage the document list, chat state, settings, and debug output. Vite builds the frontend and proxies API calls locally. |
| FastAPI and Pydantic | Routes accept HTTP requests, validate inputs, and describe responses for the interactive API docs. |
| PyMuPDF | Extracts text page by page from PDF files. |
| Sentence Transformers, MiniLM, and CPU PyTorch | Encode documents and queries into the same vector space, with one reusable model and small batches. |
| ChromaDB | Persists original chunk text, metadata, and vectors, and searches the local cosine index through the embedded Rust bindings shipped in the pinned Chroma package. |
| httpx | Sends JSON requests to Ollama and provides a mock transport for tests. |
| Ollama and Qwen 2.5 | Run local text generation. Use the 3B model by default or select 1.5B for lighter inference. |
| pytest | Verifies the pipeline and the HTTP interface with temporary storage. |

## Windows PowerShell setup

Use Python 3.11 and Node 24. The existing environment in this checkout is `D:\DocMind-AI\.venv`. These commands call its Python directly and work without activating the environment or invoking `pip.exe`.

```powershell
Set-Location D:\DocMind-AI
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Set-Location .\frontend
npm.cmd ci
```

If Ollama needs to be installed on another machine, run the [Ollama Windows installer](https://ollama.com/download/windows). Open Ollama, then run the model download command if the model is missing.

```powershell
ollama list
ollama pull qwen2.5:3b
# Optional smaller model
ollama pull qwen2.5:1.5b
Invoke-RestMethod http://localhost:11434/api/tags
```

If Ollama is stopped, open the Windows app or run `ollama serve` in its own terminal. An initial internet connection is needed to install packages and download model weights. The first upload or retrieval loads MiniLM into `data/models/`, downloading the model if needed. After its cache is populated, set `HF_HUB_OFFLINE=1` before starting FastAPI to force cache-only loading.

**Terminal 1**

```powershell
Set-Location D:\DocMind-AI
.\.venv\Scripts\python.exe -m uvicorn backend.main:create_app --factory --host 127.0.0.1 --port 8000
```

**Terminal 2**

```powershell
Set-Location D:\DocMind-AI\frontend
npm.cmd run dev
```

Open [DocMind AI](http://127.0.0.1:5173) and upload `sample\aster-quay-policies.txt`. Select **Compare both** and ask **What is the annual learning allowance at Aster Quay Robotics?** The sample says **17,500 Ember Credits**. In the RAG answer, open **Debug pipeline**, then expand **Retrieved context** to trace which words and values contributed. The first request can take longer because a model is loading. The first embedding timing includes MiniLM initialization.

## API

The [interactive API docs](http://127.0.0.1:8000/docs) show all Pydantic schemas and let you send requests.

| Method and path | Input and result |
| --- | --- |
| GET `/api/health` | Backend status. |
| GET `/api/models` | Installed Ollama models, selectable models, and Ollama reachability. |
| POST `/api/documents/upload` | Multipart `file`. Returns 201 and ingestion statistics. |
| GET `/api/documents` | Document metadata. |
| DELETE `/api/documents/{document_id}` | SHA-256 document ID. Returns 204 on deletion. |
| POST `/api/chat/normal` | Chat settings and question. Returns direct answer and debug data. |
| POST `/api/chat/rag` | Same request. Returns answer, prompt sources, ranked retrieval, and debug data. |
| POST `/api/chat/compare` | Same request. Returns `normal` and `rag` answers in one object. |
| POST `/api/retrieve` | JSON `question` and optional `top_k`. Returns matches and embedding trace without inference. |

Chat settings include `model`, `top_k` (1–10), `temperature` (0–2), and `context_window` (512–4096). Errors use an HTTP status and a JSON `detail` field. Typical errors are 400 for unreadable files, 409 for duplicate bytes, 413 for large uploads, 422 for invalid requests or budget overruns, and 503 for unavailable models or Ollama.

```powershell
Set-Location D:\DocMind-AI
curl.exe -F "file=@sample/aster-quay-policies.txt" http://127.0.0.1:8000/api/documents/upload
Invoke-RestMethod http://127.0.0.1:8000/api/health
$body = @{ question = 'What is the annual learning allowance?'; top_k = 3 } | ConvertTo-Json
$result = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/chat/rag -ContentType application/json -Body $body
$result | ConvertTo-Json -Depth 8
```

Example health response

```json
{"status":"ok"}
```

An example RAG result as a PowerShell projection, showing just the answer and top source

```powershell
$result.answer
$result.sources | Select-Object -First 1 filename,page,rank
```

```text
The annual learning allowance is 17,500 Ember Credits.
filename                page rank
--------                ---- ----
aster-quay-policies.txt    1    1
```

## Source reading order

| File | What to look for |
| --- | --- |
| `backend/config.py` | Defaults for paths, models, word chunking, local origins, and CPU threads. `DOCMIND_DATA_DIR`, `DOCMIND_MODEL_CACHE`, `DOCMIND_OLLAMA_URL`, `DOCMIND_CHUNK_SIZE`, and `DOCMIND_CHUNK_OVERLAP` override the corresponding defaults. |
| `backend/schemas.py`, `backend/errors.py` | Pydantic HTTP contracts and expected application errors. |
| `backend/services/ollama.py` | `Ollama.chat` sends messages and inference controls. `Ollama.models` reads the installed tags. |
| `backend/services/document_loader.py` | `validate_upload` checks metadata and size. `extract_pages` builds numbered page-text pairs. |
| `backend/services/chunking.py` | `split_pages` makes overlapping word windows. |
| `backend/services/embeddings.py` | `Embedder.encode` lazily loads and reuses the same CPU MiniLM for indexing and asking. |
| `backend/services/vector_db.py` | `VectorDB.add` persists rows. `search` queries the cosine index. `list`, `has`, and `delete` manage the catalog. |
| `backend/services/documents.py` | `Documents.ingest` coordinates hashing, extraction, indexing, storage, and ingestion metrics. |
| `backend/services/retrieval.py` | `retrieve` computes the query vector, times search, and returns ranked chunks and similarity. |
| `backend/services/prompt.py` | `build_prompt` sets instruction boundaries, filters matches, and fits excerpts into the available budget. |
| `backend/services/rag.py` | `Chat.normal`, `Chat.rag`, and `Chat.compare` orchestrate the three modes. `_answer` records the actual messages, sources, and token counts. |
| `backend/routes.py`, `backend/main.py` | HTTP handlers and dependency wiring through `create_app`. |
| `frontend/src/main.jsx`, `api.js` | App state, request dispatch, response rendering, and HTTP errors. |
| `frontend/src/Documents.jsx`, `Settings.jsx`, `Answer.jsx` | Document actions, model controls, source badges, retrieved context, and debug panels. |
| `frontend/src/styles.css`, `frontend/index.html`, `frontend/vite.config.js` | Responsive styling, browser entry point, and local API proxy. |
| `tests/test_docmind.py`, `tests/test_embeddings.py` | Offline pipeline tests and opt-in CPU model verification. |

## Tests and build

```powershell
Set-Location D:\DocMind-AI
.\.venv\Scripts\python.exe -m pytest -q
$env:DOCMIND_TEST_MINILM = '1'
.\.venv\Scripts\python.exe -m pytest -q tests/test_embeddings.py
Remove-Item Env:DOCMIND_TEST_MINILM
Set-Location .\frontend
npm.cmd run build
```

The ordinary suite uses real temporary Chroma storage, temporary PDFs, deterministic fixture vectors, and mocked Ollama HTTP. The opt-in test uses actual MiniLM weights and verifies that PyTorch is CPU-only. A live conversation requires Ollama and the selected Qwen model.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Ollama unavailable | Open the Ollama app and try `Invoke-RestMethod http://localhost:11434/api/tags`. |
| Selected model missing | Run `ollama pull qwen2.5:3b` or pull the 1.5B tag, then refresh model status. |
| MiniLM unavailable | Check initial network access and write access to the weights cache. For an offline run, populate the cache beforehand and set `HF_HUB_OFFLINE=1`. |
| PDF has no text | Try selecting text in the PDF viewer. Run OCR separately for image-only PDFs. |
| TXT fails to read | Save the text as UTF-8. |
| Duplicate upload | The same bytes are indexed already. Delete that document before reindexing it with changed chunk settings. |
| Slow generation | Use the 1.5B model, shorten the question, or decrease top-k or the context window. |
| No evidence or incomplete answer | Inspect retrieval scores, verify the file is indexed, and check which excerpts actually fit. Ask a more specific question or increase the context window. |
| Port already in use | Stop the process occupying 5173 or 8000. The Vite proxy targets 8000. |
| `pip.exe` is blocked | Use `.\.venv\Scripts\python.exe -m pip` under the device policy. |
