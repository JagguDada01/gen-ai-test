# TitanCloud Enterprise Cloud SRE & Incident Runbook RAG Assistant

A strictly grounded Retrieval-Augmented Generation (RAG) assistant built over the 50-page **TitanCloud Enterprise SRE & Incident Response Runbook** (`titancloud_sre_incident_runbook_50p.pdf`). It retrieves SLA terms, error-code thresholds, escalation timelines, and incident procedures from a persisted local **ChromaDB** vector store and returns `[not found]` whenever information is absent from the runbook.

---

## RAG Architecture & Workflow

```mermaid
flowchart LR
    A[titancloud_sre_incident_runbook_50p.pdf] --> B[PDF Ingestion<br/>rag/ingest.py]
    B --> C[Overlapping Chunker<br/>700 chars / 180 overlap]
    C --> D[Embedding Generator<br/>nomic-embed-text via Ollama]
    D --> E[(ChromaDB Persistent Store<br/>./chroma_db)]
    Q[User Question] --> F[Query Embedding]
    F --> E
    E -->|Top-K Cosine Chunks| G[Similarity & Grounding Gate<br/>rag/pipeline.py]
    G -->|Context + Strict JSON Prompt| H[LLM Generator<br/>qwen2.5:7b via Ollama]
    H -->|In PDF| I["{answer, sources}"]
    H -->|Absent / Below Threshold| J["{answer: '[not found]', sources: []}"]
```

### Workflow Summary
1. **Ingestion & Persistence Check (`ensure_vectorstore`)**: On startup or `answer()` call, the system opens the persisted ChromaDB collection in `./chroma_db`. If the collection already contains chunks (`148` chunks across `50` pages), it reloads directly from disk without regenerating embeddings.
2. **Retrieval (`query_vectorstore`)**: The question is embedded using the configured embedding provider (`ollama:nomic-embed-text` by default) and matched against ChromaDB using cosine distance (`hnsw:space = cosine`) to retrieve the top `TOP_K=5` chunks.
3. **Strict Grounding & `[not found]` Gate (`generate_grounded_answer`)**:
   - If the maximum cosine similarity falls below `MIN_SIMILARITY` (`0.25`), the pipeline returns `{"answer": "[not found]", "sources": []}` immediately.
   - Otherwise, the retrieved chunks (labeled with `chunk_id` and `page`) are passed to the LLM (`ollama:qwen2.5:7b`, `temperature=0.0`, JSON output) with instructions to answer **only** from the retrieved text or return `[not found]` when unsupported.
4. **Source Attribution**: Cited `chunk_id`s are validated against retrieved chunks and returned as `Page <N> (<chunk_id>)` entries in `sources`.

---

## Core Components

### 1. PDF Ingestion (`rag/ingest.py`)
- Uses `pypdf.PdfReader` to extract text page-by-page from `titancloud_sre_incident_runbook_50p.pdf` (50 pages total).
- Normalizes horizontal whitespace while preserving line and paragraph breaks.

### 2. Text Chunking (`rag/ingest.py`)
- `chunk_text()` divides each page into overlapping segments (`CHUNK_SIZE=700` characters, `CHUNK_OVERLAP=180` characters).
- Splits preferentially on natural boundaries (`\n\n`, `\n`, `. `, ` `) so policy thresholds and runbook steps remain intact.
- Produces **148 chunks** tagged with metadata: `page`, `chunk_index`, `chunk_id` (`page_<p>_chunk_<i>`), and `source`.

### 3. Embedding Generation (`rag/embeddings.py`)
- Generates dense embeddings in batches via a unified provider dispatcher configured from `.env`:
  - **Default (Local)**: Ollama (`OLLAMA_EMBED_MODEL=nomic-embed-text` at `OLLAMA_BASE_URL`)
  - **Optional Cloud APIs**: OpenAI (`text-embedding-3-small`) or Gemini (`text-embedding-004`) via `OPENAI_API_KEY` / `GEMINI_API_KEY`

### 4. ChromaDB Persistence (`rag/vectorstore.py`)
- Uses `chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)` with collection `titancloud_sre_runbook` (`hnsw:space: cosine`).
- Automatically reuses the on-disk index across runs without re-embedding unless `--rebuild` is passed.

### 5. Required Interface (`main.py` & `rag/pipeline.py`)
```python
from main import answer

result = answer("What exact service-credit percentage is owed to enterprise customers if monthly cluster uptime falls to 99.2%?")
# {
#   "answer": "25% service credit",
#   "sources": ["Page 9 (page_9_chunk_2)"]
# }
```

---

## Setup & Execution

### Prerequisites
- Python `3.11–3.13` and [`uv`](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally with `nomic-embed-text` and `qwen2.5:7b` (or set `OPENAI_API_KEY` / `GEMINI_API_KEY` in `.env`)

### Installation & Configuration
```bash
cp .env.example .env
uv sync --python 3.12
```

All provider settings, paths, and API keys are loaded from `.env` via `python-dotenv` (`rag/config.py`) with no hardcoded secrets.

### Commands
```bash
# 1. Ingest PDF and persist ChromaDB embeddings (only needed once)
uv run python main.py --ingest

# 2. Run all 5 assessment questions using the persisted DB
uv run python main.py --eval

# 3. Ask a custom question
uv run python main.py --ask "When error code ERR_PG_REPLICA_LAG is triggered, what is the maximum replication-lag threshold, in seconds, before automatic failover begins?"

# 4. Run automated unit & integration tests
uv run pytest -v
```

---

## Assessment Questions & Results (Q1–Q5)

### Generated Answers with Source References

- **Q1.** *What exact service-credit percentage is owed to enterprise customers if monthly cluster uptime falls to 99.2%?*
  - **Answer:** `25% service credit`
  - **Sources:** `['Page 9 (page_9_chunk_2)']`
- **Q2.** *When error code ERR_PG_REPLICA_LAG is triggered, what is the maximum replication-lag threshold, in seconds, before automatic failover begins?*
  - **Answer:** `45 seconds`
  - **Sources:** `['Page 22 (page_22_chunk_2)', 'Page 22 (page_22_chunk_1)']`
- **Q3.** *What is TitanCloud's current stock ticker price on the NASDAQ exchange?*
  - **Answer:** `[not found]`
  - **Sources:** `[]`
- **Q4.** *How many minutes does the L1 On-Call Engineer have to acknowledge a Severity-1 (P0) alert before it is escalated to the VP of Infrastructure?*
  - **Answer:** `15 minutes total (10 minutes after L2 page)`
  - **Sources:** `['Page 41 (page_41_chunk_1)', 'Page 41 (page_41_chunk_2)']`
- **Q5.** *What is the approved procedure for replacing a cracked screen on a company-issued iPhone 15?*
  - **Answer:** `[not found]`
  - **Sources:** `[]`

### Expected vs. Actual Generated Answers

| ID | Assessment Question | Expected Answer (from Runbook PDF) | Actual Generated Answer | Source Reference | Status |
|---|---|---|---|---|---|
| **Q1** | Service-credit percentage owed if monthly cluster uptime falls to 99.2%? | 25% service credit (99.00%–99.49% tier, Page 9) | `25% service credit` | `Page 9 (page_9_chunk_2)` | Match |
| **Q2** | Maximum replication-lag threshold (seconds) for `ERR_PG_REPLICA_LAG` before automatic failover? | 45 seconds (Page 22) | `45 seconds` | `Page 22 (page_22_chunk_2)`, `Page 22 (page_22_chunk_1)` | Match |
| **Q3** | TitanCloud's current stock ticker price on NASDAQ? | `[not found]` (not in PDF) | `[not found]` | `[]` | Match |
| **Q4** | Minutes before Severity-1 (P0) alert escalates to VP of Infrastructure? | 15 minutes total (5 min L1 ack -> L2 page; 15 min total -> VP of Infrastructure, Page 41) | `15 minutes total (10 minutes after L2 page)` | `Page 41 (page_41_chunk_1)`, `Page 41 (page_41_chunk_2)` | Match |
| **Q5** | Approved procedure for replacing a cracked screen on a company-issued iPhone 15? | `[not found]` (not in PDF) | `[not found]` | `[]` | Match |

---

## Execution Output Screenshot

![Project Execution Output](docs/execution_output.png)
