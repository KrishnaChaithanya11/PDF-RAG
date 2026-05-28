"""
FastAPI server for the PDF RAG application.
Endpoints:
  POST /upload     — ingest a PDF
  POST /ask        — answer a question
  GET  /status     — pipeline readiness
  GET  /           — serve the frontend HTML
"""

import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_engine import RAGPipeline

app = FastAPI(title="PDF RAG", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

pipeline = RAGPipeline()
FRONTEND_PATH = Path(__file__).parent / "index.html"


# ── Models ────────────────────────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def root():
    return FRONTEND_PATH.read_text()


@app.get("/status")
async def status():
    return {
        "ready": pipeline.ready,
        "pdf": pipeline.pdf_name,
        "chunks": len(pipeline.chunks),
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = pipeline.ingest(tmp_path, file.filename)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)

    return JSONResponse({
        "ok": True,
        "filename": file.filename,
        **result,
    })


@app.post("/ask")
async def ask_question(req: QuestionRequest):
    if not pipeline.ready:
        raise HTTPException(status_code=400, detail="No PDF loaded. Please upload a PDF first.")

    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    result = pipeline.ask(req.question)

    citations = []
    for rc in result.citations:
        citations.append({
            "chunk_id": rc.chunk.id + 1,
            "page": rc.chunk.page,
            "heading": rc.chunk.heading,
            "score": round(rc.score, 4),
            "preview": rc.chunk.text[:280] + ("…" if len(rc.chunk.text) > 280 else ""),
            "full_text": rc.chunk.text,
        })

    return JSONResponse({
        "answer": result.answer,
        "citations": citations,
        "elapsed_s": result.elapsed_s,
        "used_llm": result.used_llm,
        "pdf": pipeline.pdf_name,
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
