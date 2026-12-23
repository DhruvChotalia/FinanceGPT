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
from app.eval.ragas_eval import evaluate_rag_response
from app.eval.mlflow_tracker import log_rag_result, get_experiment_summary
from app.observability.langfuse_client import trace_llm_call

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
        "http://localhost:5174",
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
    allowed = {".pdf", ".docx", ".txt", ".htm", ".html"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, f"Unsupported file type: {suffix}. Use PDF, DOCX, TXT, or HTM.")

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
    """List all ingested documents — merges in-memory jobs with ChromaDB for persistence across restarts."""
    ready = [j for j in ingestion_jobs.values() if j["status"] == "ready"]

    # Also surface any docs already in ChromaDB that aren't in the in-memory tracker
    try:
        from app.pipeline.ingester import get_chroma
        chroma = get_chroma()
        col = chroma.get_or_create_collection("financegpt_documents")
        if col.count() > 0:
            all_chunks = col.get(where={"is_parent": "false"}, include=["metadatas"])
            known_ids = {j["doc_id"] for j in ready}
            # Count chunks per doc_id and collect filename metadata
            doc_meta: dict[str, dict] = {}
            for m in all_chunks["metadatas"]:
                did = m.get("doc_id", "")
                if not did:
                    continue
                if did not in doc_meta:
                    doc_meta[did] = {"chunk_count": 0, "filename": m.get("filename", "")}
                doc_meta[did]["chunk_count"] += 1

            # Auto-delete stale entries that have no filename (uploaded before the fix)
            stale_ids_to_delete = []
            for did, info in list(doc_meta.items()):
                if not info["filename"]:
                    stale = col.get(where={"doc_id": did}, include=[])
                    stale_ids_to_delete.extend(stale["ids"])
                    del doc_meta[did]
            if stale_ids_to_delete:
                col.delete(ids=stale_ids_to_delete)
                logger.info(f"Auto-cleaned {len(stale_ids_to_delete)} stale chunks with no filename")

            # Deduplicate by filename — keep the doc_id with the most chunks
            best_by_filename: dict[str, tuple[str, dict]] = {}
            for did, info in doc_meta.items():
                fname = info["filename"]
                existing = best_by_filename.get(fname)
                if not existing or info["chunk_count"] > existing[1]["chunk_count"]:
                    best_by_filename[fname] = (did, info)

            for fname, (doc_id, info) in best_by_filename.items():
                if doc_id not in known_ids:
                    ready.append({
                        "doc_id":      doc_id,
                        "filename":    fname,
                        "company":     fname.replace("_", " ").replace("-", " ").rsplit(".", 1)[0].title(),
                        "report_type": "Annual Report",
                        "fiscal_year": "",
                        "chunk_count": info["chunk_count"],
                        "page_count":  0,
                        "status":      "ready",
                        "kpis":        {},
                    })
                    known_ids.add(doc_id)
    except Exception:
        pass

    return {"documents": ready, "total": len(ready)}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    """Remove all ChromaDB chunks for a document and purge from in-memory jobs."""
    try:
        from app.pipeline.ingester import get_chroma
        chroma = get_chroma()
        col = chroma.get_or_create_collection("financegpt_documents")
        # Fetch IDs for this doc_id then delete
        result = col.get(where={"doc_id": doc_id}, include=[])
        if result["ids"]:
            col.delete(ids=result["ids"])
            logger.info(f"Deleted {len(result['ids'])} chunks for doc_id={doc_id}")
    except Exception as e:
        logger.warning(f"ChromaDB delete failed: {e}")
    # Remove from in-memory job tracker
    ingestion_jobs.pop(doc_id, None)
    return {"deleted": doc_id}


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

    # Async RAGAS eval + MLflow logging (non-blocking)
    contexts = [c.get("content", "") for c in citations] if citations else []
    asyncio.create_task(_eval_and_log(
        question=req.query,
        answer=result["answer"],
        contexts=contexts,
        latency_ms=result["latency_ms"],
        tokens_in=0,
        tokens_out=tokens_used,
    ))

    return result


async def _eval_and_log(
    question: str,
    answer: str,
    contexts: list[str],
    latency_ms: int,
    tokens_in: int,
    tokens_out: int,
):
    try:
        scores = await evaluate_rag_response(question, answer, contexts)
        log_rag_result(
            question=question,
            num_chunks=len(contexts),
            ragas_scores=scores.to_dict(),
            latency_ms=latency_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )
    except Exception as e:
        logger.debug(f"Eval/log failed (non-critical): {e}")


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest, request: Request):
    """
    SSE streaming chat endpoint.
    Emits: trace_step | observation | token | done events.
    """
    async def event_generator() -> AsyncGenerator[str, None]:
        # Cache check first — stream tokens so the frontend renders content
        if req.use_cache:
            cached = cache_lookup(req.query)
            if cached:
                answer = cached.get("answer", "")
                for word in answer.split(" "):
                    yield f"data: {json.dumps({'type': 'token', 'data': word + ' '})}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'data': cached})}\n\n"
                return

        import threading

        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def run_sync():
            try:
                for event in stream_agent(req.query, req.conversation, req.doc_id):
                    loop.call_soon_threadsafe(q.put_nowait, event)
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, {"type": "error", "data": str(exc)})
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)  # sentinel

        thread = threading.Thread(target=run_sync, daemon=True)
        thread.start()

        answer_parts = []
        final_data = {}

        while True:
            if await request.is_disconnected():
                break
            try:
                # Wait up to 20s for next event; yield heartbeat if nothing arrives
                event = await asyncio.wait_for(q.get(), timeout=20.0)
            except asyncio.TimeoutError:
                yield ": heartbeat\n\n"
                continue
            if event is None:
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


@app.get("/api/experiments/summary")
def experiments_summary():
    """Return MLflow experiment summary (avg RAGAS metrics across all runs)."""
    return get_experiment_summary()


@app.post("/api/feedback")
async def submit_feedback(payload: dict):
    """Record user thumbs up/down for a message."""
    message_id = payload.get("message_id")
    rating = payload.get("rating")  # 1 = thumbs up, -1 = thumbs down
    if not message_id or rating not in (1, -1):
        raise HTTPException(400, "message_id and rating (1 or -1) required")
    logger.info(f"Feedback: message={message_id} rating={rating}")
    return {"status": "recorded"}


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
