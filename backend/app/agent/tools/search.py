"""DocumentSearchTool — hybrid retrieval with citation building."""

import logging
from app.retrieval.retriever import retrieve, RetrievedChunk

logger = logging.getLogger(__name__)


def document_search(query: str, doc_id: str | None = None, top_k: int = 5) -> dict:
    """
    Retrieve relevant passages from financial documents.
    Returns context text + structured citations.
    """
    # Disable HyDE, multi-query, and cross-encoder reranker in agent loops:
    # - Agent already reformulates queries itself
    # - Cross-encoder takes 45s on Railway CPU (times out the connection)
    # - RRF + dense scores are fast and sufficient
    chunks = retrieve(query, doc_id=doc_id, top_k_final=top_k, use_hyde=False, use_multi_query=False, use_reranker=False)
    if not chunks:
        return {"context": "No relevant information found.", "citations": []}

    context_parts = []
    citations = []

    for i, chunk in enumerate(chunks, 1):
        source = f"[{i}] Page {chunk.page_number}, {chunk.section}"
        context_parts.append(f"{source}:\n{chunk.content}\n")
        citations.append({
            "ref":      i,
            "chunk_id": chunk.id,
            "doc_id":   chunk.doc_id,
            "page":     chunk.page_number,
            "section":  chunk.section,
            "type":     chunk.chunk_type,
            "score":    round(chunk.score, 4),
            "excerpt":  chunk.compressed_content[:200],
        })

    return {
        "context":   "\n".join(context_parts),
        "citations": citations,
    }
