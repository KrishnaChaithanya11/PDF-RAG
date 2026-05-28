"""
RAG Engine — PDF chunking, TF-IDF retrieval, and answer generation.
100% offline: no model downloads, no paid APIs.

Embedding: TF-IDF vectors (scikit-learn) + cosine similarity
LLM: Ollama (local) with extractive fallback when unavailable
"""

import re
import json
import time
import urllib.request
import urllib.error
from dataclasses import dataclass
from typing import Optional

import fitz  # PyMuPDF
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Config ─────────────────────────────────────────────────────────────────
CHUNK_TARGET  = 400   # target words per chunk
CHUNK_OVERLAP = 80    # overlap words between consecutive chunks
TOP_K         = 5     # chunks to retrieve per question
OLLAMA_URL    = "http://localhost:11434/api/generate"
OLLAMA_MODEL  = "llama3"   # change to: mistral / phi3 / gemma / etc.


# ── Data structures ────────────────────────────────────────────────────────
@dataclass
class Chunk:
    id: int
    text: str
    page: int
    heading: str
    char_start: int
    char_end: int
    word_count: int

@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float

@dataclass
class RAGResult:
    answer: str
    citations: list
    elapsed_s: float
    used_llm: bool


# ── PDF Semantic Chunker ────────────────────────────────────────────────────
class SemanticChunker:
    HEADING_RE = re.compile(
        r'^(?:'
        r'\d+[\.\d]*\s+[A-Z]'
        r'|[A-Z][A-Z\s]{3,40}$'
        r'|(?:Abstract|Introduction|Conclusion|References|Appendix|Summary|Background|Methods?|Results?|Discussion)'
        r')',
        re.MULTILINE,
    )

    def extract_blocks(self, pdf_path: str) -> list:
        doc = fitz.open(pdf_path)
        blocks = []
        char_cursor = 0

        for page_num, page in enumerate(doc, start=1):
            page_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                lines_text, max_size, is_bold = [], 0.0, False
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        txt = span.get("text", "").strip()
                        if txt:
                            lines_text.append(txt)
                            size = span.get("size", 0)
                            if size > max_size:
                                max_size = size
                            if span.get("flags", 0) & (1 << 4):
                                is_bold = True

                text = " ".join(lines_text).strip()
                if not text:
                    continue

                blocks.append({
                    "text": text,
                    "page": page_num,
                    "font_size": max_size,
                    "is_bold": is_bold,
                    "char_start": char_cursor,
                })
                char_cursor += len(text) + 1

        doc.close()
        return blocks

    def classify_heading(self, block: dict, median_size: float) -> bool:
        text = block["text"]
        if len(text.split()) > 20:
            return False
        if block["font_size"] > median_size * 1.15:
            return True
        if block["is_bold"] and len(text.split()) <= 10:
            return True
        if self.HEADING_RE.match(text):
            return True
        return False

    def chunk(self, pdf_path: str) -> list:
        blocks = self.extract_blocks(pdf_path)
        if not blocks:
            return []

        sizes = [b["font_size"] for b in blocks if b["font_size"] > 0]
        median_size = sorted(sizes)[len(sizes) // 2] if sizes else 12.0

        for b in blocks:
            b["is_heading"] = self.classify_heading(b, median_size)

        chunks = []
        current_words = []
        current_page = blocks[0]["page"]
        current_heading = ""
        current_char_start = 0

        def flush(words, page, heading, char_start):
            if not words:
                return None
            text = " ".join(words)
            return Chunk(
                id=len(chunks),
                text=text,
                page=page,
                heading=heading,
                char_start=char_start,
                char_end=char_start + len(text),
                word_count=len(words),
            )

        for block in blocks:
            if block["is_heading"]:
                if current_words:
                    c = flush(current_words, current_page, current_heading, current_char_start)
                    if c:
                        chunks.append(c)
                    current_words = current_words[-CHUNK_OVERLAP:] if len(current_words) > CHUNK_OVERLAP else []
                    current_char_start = block["char_start"]
                current_heading = block["text"]
                current_page = block["page"]
                current_words.extend(block["text"].split())
                continue

            if current_page != block["page"] and not current_words:
                current_page = block["page"]
                current_char_start = block["char_start"]

            current_words.extend(block["text"].split())

            while len(current_words) >= CHUNK_TARGET:
                c = flush(current_words[:CHUNK_TARGET], current_page, current_heading, current_char_start)
                if c:
                    chunks.append(c)
                current_words = current_words[CHUNK_TARGET - CHUNK_OVERLAP:]
                current_page = block["page"]
                current_char_start = block["char_start"]

        if current_words:
            c = flush(current_words, current_page, current_heading, current_char_start)
            if c:
                chunks.append(c)

        for idx, ch in enumerate(chunks):
            ch.id = idx

        return chunks


# ── TF-IDF Vector Store ────────────────────────────────────────────────────
class VectorStore:
    """
    TF-IDF based retrieval. Fast, offline, no model downloads required.
    Adds bigrams and sublinear TF scaling for better retrieval quality.
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),      # unigrams + bigrams
            sublinear_tf=True,       # log(1+tf) instead of raw tf
            min_df=1,
            max_df=1.0,
            stop_words='english',
        )
        self.matrix = None
        self.chunks: list = []

    def _chunk_repr(self, c: Chunk) -> str:
        prefix = f"{c.heading} {c.heading} " if c.heading else ""  # repeat heading for weight
        return prefix + c.text

    def build(self, chunks: list):
        self.chunks = chunks
        texts = [self._chunk_repr(c) for c in chunks]
        self.matrix = self.vectorizer.fit_transform(texts)

    def search(self, query: str, k: int = TOP_K) -> list:
        if self.matrix is None or not self.chunks:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix)[0]
        top_indices = np.argsort(scores)[::-1][:k]
        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score > 0:
                results.append(RetrievedChunk(chunk=self.chunks[idx], score=score))
        return results


# ── LLM Interface ────────────────────────────────────────────────────────────
def _call_ollama(prompt: str) -> Optional[str]:
    payload = json.dumps({
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 600},
    }).encode()
    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
            return data.get("response", "").strip()
    except Exception:
        return None


def _extractive_answer(question: str, chunks: list) -> str:
    q_words = set(re.findall(r'\b\w{4,}\b', question.lower()))
    best_sentence = ""
    best_overlap = -1

    for rc in chunks:
        sentences = re.split(r'(?<=[.!?])\s+', rc.chunk.text)
        for sent in sentences:
            s_words = set(re.findall(r'\b\w{4,}\b', sent.lower()))
            overlap = len(q_words & s_words)
            if overlap > best_overlap and len(sent.split()) > 5:
                best_overlap = overlap
                best_sentence = sent

    if best_sentence:
        return (
            f"Based on the document:\n\n\"{best_sentence}\"\n\n"
            f"─── Extractive mode (no local LLM detected) ───\n"
            f"Install Ollama and run `ollama pull {OLLAMA_MODEL}` for generative answers.\n"
            f"See: https://ollama.ai"
        )
    return "Could not find a relevant answer in the document for this question."


def generate_answer(question: str, retrieved: list) -> tuple:
    context_parts = []
    for i, rc in enumerate(retrieved, 1):
        heading = f" [{rc.chunk.heading}]" if rc.chunk.heading else ""
        context_parts.append(
            f"[Chunk {i} | Page {rc.chunk.page}{heading}]\n{rc.chunk.text}"
        )
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are a precise document Q&A assistant. Answer using ONLY the document chunks below.
If the answer is not present, respond: "This information is not found in the document."

Rules:
- Cite every claim with (Chunk N) notation
- Be concise and faithful — no information beyond the chunks
- Do not hallucinate or infer beyond what is written

DOCUMENT CHUNKS:
{context}

QUESTION: {question}

ANSWER:"""

    llm_response = _call_ollama(prompt)
    if llm_response:
        return llm_response, True
    return _extractive_answer(question, retrieved), False


# ── Main RAG Pipeline ────────────────────────────────────────────────────────
class RAGPipeline:
    def __init__(self):
        self.chunker = SemanticChunker()
        self.store = VectorStore()
        self.chunks: list = []
        self.pdf_name: str = ""
        self.ready = False

    def ingest(self, pdf_path: str, filename: str) -> dict:
        t0 = time.time()
        self.chunks = self.chunker.chunk(pdf_path)
        self.store.build(self.chunks)
        self.pdf_name = filename
        self.ready = True
        elapsed = time.time() - t0
        pages = max((c.page for c in self.chunks), default=0)
        return {
            "chunks": len(self.chunks),
            "pages": pages,
            "elapsed_s": round(elapsed, 2),
        }

    def ask(self, question: str) -> RAGResult:
        if not self.ready:
            raise RuntimeError("No PDF ingested yet.")
        t0 = time.time()
        retrieved = self.store.search(question, k=TOP_K)
        answer, used_llm = generate_answer(question, retrieved)
        elapsed = time.time() - t0
        return RAGResult(
            answer=answer,
            citations=retrieved,
            elapsed_s=round(elapsed, 2),
            used_llm=used_llm,
        )
