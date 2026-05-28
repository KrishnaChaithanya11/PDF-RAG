# PDF RAG — Native Document Q&A

A fully local RAG (Retrieval-Augmented Generation) system. No paid APIs — everything runs on your machine.

---

## Architecture

```
PDF → SemanticChunker → VectorStore (FAISS) ← Embedding (all-MiniLM-L6-v2)
                                   ↓
       User Query → Embed → Similarity Search → Top-K Chunks → LLM → Answer
```

### Components

| Component | Technology | Notes |
|-----------|-----------|-------|
| PDF parsing | PyMuPDF (fitz) | Preserves font size, bold flags for heading detection |
| Chunking | Custom `SemanticChunker` | Splits at headings, paragraphs, overlapping windows |
| Embeddings | `sentence-transformers` `all-MiniLM-L6-v2` | ~80 MB, runs on CPU, no GPU needed |
| Vector search | FAISS `IndexFlatIP` | Cosine similarity via normalised inner product |
| LLM (generative) | Ollama (llama3 / mistral / phi3) | Optional — needs Ollama installed locally |
| LLM (fallback) | Extractive (keyword overlap) | Works without Ollama |
| Backend | FastAPI + Uvicorn | Serves both API and frontend |
| Frontend | Vanilla HTML/CSS/JS | Dark terminal aesthetic, no build step |

---

## Setup

### 1. Install Python dependencies

```bash
pip install fastapi uvicorn pymupdf sentence-transformers faiss-cpu python-multipart pydantic
```

### 2. (Recommended) Install Ollama for generative answers

```bash
# macOS / Linux
curl -fsSL https://ollama.ai/install.sh | sh

# Then pull a model (choose one):
ollama pull llama3        # Best quality, ~4GB
ollama pull mistral       # Fast, good quality, ~4GB
ollama pull phi3          # Smallest, ~2GB
```

Without Ollama, the system still works — it returns extractive answers from the most relevant chunk.

### 3. Start the server

```bash
chmod +x start.sh
./start.sh
```

Or directly:
```bash
python3 server.py
```

### 4. Open the UI

Navigate to **http://localhost:8000** in your browser.

---

## How Chunking Works

The `SemanticChunker` uses three strategies:

**1. Structural signals from PDF**
- Font size relative to page median → heading detection
- Bold flag from span flags → heading detection  
- Regex patterns for common heading formats (`1.2 Title`, `ABSTRACT`, etc.)

**2. Boundary-aware splitting**
- Flushes current chunk when a heading is detected (section boundary)
- Splits at ~400 words otherwise (configurable via `CHUNK_TARGET`)

**3. Overlapping windows**
- Last 80 words of each chunk are repeated at the start of the next
- Ensures context isn't lost at boundaries

**Tuning** (in `rag_engine.py`):
```python
CHUNK_TARGET  = 400   # target words per chunk
CHUNK_OVERLAP = 80    # overlap words
TOP_K         = 5     # chunks retrieved per question
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Frontend HTML |
| `GET` | `/status` | Pipeline readiness, PDF name, chunk count |
| `POST` | `/upload` | Upload PDF → triggers chunking + indexing |
| `POST` | `/ask` | `{"question": "..."}` → answer + citations |

---

## Performance

- **Indexing a 50-page PDF**: typically 5–15 seconds on CPU
- **Query latency** (retrieval only): ~100–300ms
- **Query latency** (with Ollama llama3): ~5–30s depending on hardware
- **Memory**: ~500MB RAM for model + index

---

## Changing the LLM

Edit `rag_engine.py`:
```python
OLLAMA_MODEL = "mistral"   # or phi3, gemma, etc.
```

To use a different embedding model (larger = better quality, slower):
```python
EMBED_MODEL = "all-mpnet-base-v2"   # larger, higher quality
```

---

## Faithfulness Design

The system is designed to avoid hallucination:

1. **Grounded prompt**: LLM is instructed to answer only from provided chunks
2. **Explicit refusal instruction**: "If not in the chunks, say so"
3. **Citation requirement**: LLM must cite `(Chunk N)` for each claim
4. **Extractive fallback**: When no LLM, returns verbatim sentences from the document
5. **Score display**: Cosine similarity scores show how confident each retrieval was
