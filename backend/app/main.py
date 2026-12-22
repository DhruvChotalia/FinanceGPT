"""
FinanceGPT — Agentic Financial Document Intelligence
FastAPI backend with SSE streaming, async ingestion, semantic caching.
"""

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.pipeline.ingester import run_ingestion_pipeline, get_embedder
from app.cache.semantic_cache import cache_lookup, cache_store, get_cache_stats
from app.agent.react import stream_agent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# In-memory ingestion job tracker (use Redis in production scale-out)
ingestion_jobs: dict[str, dict] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading embedding model at startup...")
    get_embedder()  # pre-warm — avoids cold-start latency on first request
    logger.info("FinanceGPT ready.")
    yield


app = FastAPI(
    title="FinanceGPT — Agentic Financial Document Intelligence",
    description="Production RAG platform: hybrid retrieval + ReAct agent + RAGAS eval",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "https://financegpt-dhruv.netlify.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request Models ────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    query:        str = Field(..., min_length=1)
    doc_id:       str | None = None
    conversation: list[dict] = Field(default_factory=list)
    use_cache:    bool = True


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


@app.post("/api/documents/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """
    Upload a PDF/DOCX/TXT document. Returns a job_id immediately.
    Frontend polls /api/documents/status/{job_id} for progress.
    """
    allowed = {".pdf", ".docx", ".txt"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, f"Unsupported file type: {suffix}. Use PDF, DOCX, or TXT.")

    import uuid
    doc_id = str(uuid.uuid4())
    job_id = doc_id

    # Save file to documents dir
    settings.documents_dir.mkdir(parents=True, exist_ok=True)
    file_path = settings.documents_dir / f"{doc_id}{suffix}"
    content = await file.read()
    file_path.write_bytes(content)

    # Register job
    ingestion_jobs[job_id] = {
        "job_id":   job_id,
        "doc_id":   doc_id,
        "filename": file.filename,
        "status":   "queued",
        "progress": 0,
        "message":  "Queued for processing",
        "created_at": datetime.utcnow().isoformat(),
    }

    background_tasks.add_task(_run_ingestion_job, job_id, doc_id, file_path)

    return {"job_id": job_id, "doc_id": doc_id, "message": "Ingestion started"}


async def _run_ingestion_job(job_id: str, doc_id: str, file_path: Path):
    """Background task: run full ingestion pipeline and update job status."""

    async def on_progress(msg: str, pct: int):
        ingestion_jobs[job_id]["message"] = msg
        ingestion_jobs[job_id]["progress"] = pct
        ingestion_jobs[job_id]["status"] = "processing"

    try:
        result = await run_ingestion_pipeline(file_path, doc_id, progress=on_progress)
        ingestion_jobs[job_id].update({
            "status":     "ready",
            "progress":   100,
            "message":    "Ingestion complete",
            "company":    result["company"],
            "report_type": result["report_type"],
            "fiscal_year": result["fiscal_year"],
            "page_count": result["page_count"],
            "chunk_count": result["chunk_count"],
            "kpis":       result["kpis"],
        })
    except Exception as e:
        logger.error(f"Ingestion failed for {doc_id}: {e}")
        ingestion_jobs[job_id].update({
            "status":  "failed",
            "message": str(e),
        })


@app.get("/api/documents/status/{job_id}")
def get_job_status(job_id: str):
    if job_id not in ingestion_jobs:
        raise HTTPException(404, "Job not found")
    return ingestion_jobs[job_id]


@app.get("/api/documents")
def list_documents():
    """List all ingested documents with metadata."""
    ready = [j for j in ingestion_jobs.values() if j["status"] == "ready"]
    return {"documents": ready, "total": len(ready)}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """
    Non-streaming chat endpoint. Checks semantic cache first.
    Use /api/chat/stream for SSE streaming.
    """
    # Cache lookup
    if req.use_cache:
        cached = cache_lookup(req.query)
        if cached:
            return cached

    t0 = time.time()
    # Collect full streamed response
    answer_parts = []
    citations = []
    trace = []
    tokens_used = 0

    for event in stream_agent(req.query, req.conversation, req.doc_id):
        if event["type"] == "token":
            answer_parts.append(event["data"])
        elif event["type"] == "done":
            d = event["data"]
            citations = d.get("citations", [])
            trace = d.get("trace", [])
            tokens_used = d.get("tokens_used", 0)

    result = {
        "answer":      "".join(answer_parts),
        "citations":   citations,
        "trace":       trace,
        "tokens_used": tokens_used,
        "latency_ms":  int((time.time() - t0) * 1000),
        "cached":      False,
        "timestamp":   datetime.utcnow().isoformat(),
    }

    if req.use_cache:
        cache_store(req.query, result)

    return result


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest, request: Request):
    """
    SSE streaming chat endpoint.
    Emits: trace_step | observation | token | done events.
    """
    async def event_generator() -> AsyncGenerator[str, None]:
        # Cache check first
        if req.use_cache:
            cached = cache_lookup(req.query)
            if cached:
                yield f"data: {json.dumps({'type': 'cached', 'data': cached})}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'data': cached})}\n\n"
                return

        loop = asyncio.get_event_loop()

        def run_sync():
            return list(stream_agent(req.query, req.conversation, req.doc_id))

        events = await loop.run_in_executor(None, run_sync)
        answer_parts = []
        final_data = {}

        for event in events:
            if await request.is_disconnected():
                break
            yield f"data: {json.dumps(event)}\n\n"
            if event["type"] == "token":
                answer_parts.append(event["data"])
            elif event["type"] == "done":
                final_data = event["data"]

        if answer_parts and req.use_cache:
            result = {"answer": "".join(answer_parts), **final_data}
            cache_store(req.query, result)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/cache/stats")
def cache_stats():
    return get_cache_stats()


@app.get("/api/health/detailed")
def detailed_health():
    """Check all subsystem health."""
    status = {"api": "ok", "timestamp": datetime.utcnow().isoformat()}
    try:
        from app.pipeline.ingester import get_chroma
        get_chroma().heartbeat()
        status["chromadb"] = "ok"
    except Exception as e:
        status["chromadb"] = f"error: {e}"
    try:
        from app.cache.semantic_cache import get_redis
        get_redis().ping()
        status["redis"] = "ok"
    except Exception as e:
        status["redis"] = f"error: {e}"
    return status
