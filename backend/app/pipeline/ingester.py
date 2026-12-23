"""
Sub-system 1: Ingestion Orchestrator
Full pipeline: parse → chunk → vision analysis → embed → store
Runs async with progress callbacks for the UI.
"""

import base64
import logging
import re
from pathlib import Path
from typing import Callable, Awaitable, Optional

import anthropic
import chromadb
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.pipeline.parser import parse_document, ParsedChunk
from app.pipeline.chunker import build_hierarchical_chunks, HierarchicalChunk

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, int], Awaitable[None]]  # (status_msg, pct)

_embedder: Optional[SentenceTransformer] = None
_chroma_client = None  # chromadb.HttpClient instance


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        _embedder = SentenceTransformer(settings.embedding_model)
    return _embedder


def get_chroma() -> chromadb.HttpClient:
    global _chroma_client
    if _chroma_client is None:
        ssl = settings.chroma_port == 443
        _chroma_client = chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port,
            ssl=ssl,
        )
    return _chroma_client


def _describe_chart_with_vision(image_bytes: bytes) -> str:
    """Send chart image to Claude Vision and get financial description."""
    try:
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        b64 = base64.standard_b64encode(image_bytes).decode("utf-8")
        response = client.messages.create(
            model=settings.model,
            max_tokens=300,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": b64},
                    },
                    {
                        "type": "text",
                        "text": (
                            "This is a chart from a financial report. Describe it concisely: "
                            "what type of chart, what metric it shows, the key values/trend, "
                            "and any notable data points. Be specific with numbers if visible. "
                            "Max 150 words."
                        ),
                    },
                ],
            }],
        )
        return f"[CHART DESCRIPTION] {response.content[0].text}"
    except Exception as e:
        logger.warning(f"Vision analysis failed: {e}")
        return "[CHART — analysis unavailable]"


def _extract_financial_kpis(text: str) -> dict:
    """Auto-extract key financial metrics from document text."""
    kpis = {}
    patterns = {
        "revenue": r"(?:total\s+)?(?:net\s+)?revenue[s]?\s*[\$:]?\s*([\$\d,\.]+\s*(?:billion|million|B|M)?)",
        "net_income": r"net\s+(?:income|earnings|profit)\s*[\$:]?\s*([\$\d,\.]+\s*(?:billion|million|B|M)?)",
        "eps": r"(?:basic\s+)?(?:diluted\s+)?earnings\s+per\s+share\s*[\$:]?\s*([\$\d,\.]+)",
        "total_assets": r"total\s+assets\s*[\$:]?\s*([\$\d,\.]+\s*(?:billion|million|B|M)?)",
        "dividends": r"dividend[s]?\s+per\s+share\s*[\$:]?\s*([\$\d,\.]+)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            kpis[key] = match.group(1).strip()
    return kpis


async def run_ingestion_pipeline(
    file_path: Path,
    doc_id: str,
    progress: ProgressCallback | None = None,
) -> dict:
    """
    Full ingestion pipeline with progress reporting.
    Returns summary dict with chunk counts and extracted metadata.
    """
    async def emit(msg: str, pct: int):
        logger.info(f"[{pct}%] {msg}")
        if progress:
            await progress(msg, pct)

    await emit("Parsing document structure...", 5)
    parsed = parse_document(file_path)

    await emit(f"Parsed {parsed.page_count} pages, {len(parsed.chunks)} raw chunks", 20)

    # Claude Vision for chart chunks
    chart_chunks = [c for c in parsed.chunks if c.chunk_type == "chart_description"]
    if chart_chunks:
        await emit(f"Analyzing {len(chart_chunks)} chart(s) with Claude Vision...", 25)
        for i, chunk in enumerate(chart_chunks):
            if chunk.image_bytes:
                chunk.content = _describe_chart_with_vision(chunk.image_bytes)
                chunk.quality_score = 0.75
                chunk.image_bytes = None  # don't store raw bytes in DB

    await emit("Building hierarchical chunk tree...", 40)
    h_chunks = build_hierarchical_chunks(parsed.chunks, doc_id)

    # Filter low-quality chunks
    h_chunks = [c for c in h_chunks if c.quality_score >= 0.2]

    await emit(f"Embedding {len(h_chunks)} chunks...", 55)
    embedder = get_embedder()
    texts = [c.content for c in h_chunks]
    embeddings = embedder.encode(texts, batch_size=32, show_progress_bar=False).tolist()

    await emit("Storing in ChromaDB...", 75)
    chroma = get_chroma()
    collection = chroma.get_or_create_collection(
        name="financegpt_documents",
        metadata={"hnsw:space": "cosine"},
    )

    # Upsert in batches of 100
    batch_size = 100
    for i in range(0, len(h_chunks), batch_size):
        batch = h_chunks[i: i + batch_size]
        batch_emb = embeddings[i: i + batch_size]
        collection.upsert(
            ids=[c.id for c in batch],
            embeddings=batch_emb,
            documents=[c.content for c in batch],
            metadatas=[{
                "doc_id":      doc_id,
                "filename":    file_path.name,
                "page":        c.page_number if c.page_number is not None else 0,
                "section":     (c.section or "")[:100],
                "chunk_type":  c.chunk_type or "text",
                "parent_id":   c.parent_id or "",
                # Tables/charts have no parent but must be retrievable as leaves
                "is_parent":   "true" if (c.parent_id is None and c.chunk_type == "text") else "false",
            } for c in batch],
        )

    await emit("Extracting financial KPIs...", 90)
    all_text = " ".join(c.content for c in h_chunks[:20])  # first 20 chunks
    kpis = _extract_financial_kpis(all_text)

    await emit("Ingestion complete.", 100)

    return {
        "doc_id":       doc_id,
        "filename":     parsed.filename,
        "company":      parsed.company,
        "report_type":  parsed.report_type,
        "fiscal_year":  parsed.fiscal_year,
        "page_count":   parsed.page_count,
        "chunk_count":  len(h_chunks),
        "is_scanned":   parsed.is_scanned,
        "kpis":         kpis,
        "chunks":       h_chunks,
    }
