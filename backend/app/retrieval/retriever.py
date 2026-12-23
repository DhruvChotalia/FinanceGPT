"""
Sub-system 2: Hybrid Retrieval Engine
4-stage pipeline:
  1. Query expansion (HyDE + multi-query paraphrases)
  2. Hybrid retrieval (BM25 sparse + dense semantic)
  3. Reciprocal Rank Fusion (RRF) merge
  4. Cross-encoder reranking + contextual compression
"""

import logging
from dataclasses import dataclass
from typing import Optional

import anthropic
import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

from app.config import settings
from app.pipeline.ingester import get_embedder, get_chroma

logger = logging.getLogger(__name__)

_reranker: Optional[CrossEncoder] = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        logger.info("Loading cross-encoder reranker...")
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker


@dataclass
class RetrievedChunk:
    id: str
    content: str
    page_number: int
    section: str
    chunk_type: str
    doc_id: str
    parent_id: str
    score: float            # final reranked score
    rrf_score: float        # pre-rerank RRF score
    compressed_content: str = ""  # after contextual compression


# ── Stage 1: Query Expansion ─────────────────────────────────────────────────

def _generate_hyde_document(query: str) -> str:
    """
    HyDE: generate a hypothetical answer document, then embed that
    instead of the raw query. Improves recall significantly.
    """
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    response = client.messages.create(
        model=settings.model,
        max_tokens=200,
        messages=[{
            "role": "user",
            "content": (
                f"Write a 2-3 sentence passage from a financial report that would "
                f"perfectly answer this question: '{query}'. "
                f"Use realistic financial language and numbers. "
                f"Do not say 'the answer is' — write as if you are the report."
            ),
        }],
    )
    return response.content[0].text


def _generate_query_paraphrases(query: str) -> list[str]:
    """Generate 2 paraphrases of the query for multi-query retrieval."""
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    response = client.messages.create(
        model=settings.model,
        max_tokens=150,
        messages=[{
            "role": "user",
            "content": (
                f"Generate exactly 2 alternative phrasings of this financial question. "
                f"Return only the 2 questions, one per line, no numbering:\n\n{query}"
            ),
        }],
    )
    lines = [l.strip() for l in response.content[0].text.strip().split("\n") if l.strip()]
    return lines[:2]


# ── Stage 2: BM25 Sparse Retrieval ──────────────────────────────────────────

def _bm25_retrieve(
    query: str,
    all_docs: list[dict],
    top_k: int,
) -> list[tuple[str, float]]:
    """BM25 keyword search over all document chunks. Returns (id, score) list."""
    if not all_docs:
        return []
    tokenized_corpus = [doc["content"].lower().split() for doc in all_docs]
    bm25 = BM25Okapi(tokenized_corpus)
    query_tokens = query.lower().split()
    scores = bm25.get_scores(query_tokens)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(all_docs[i]["id"], float(scores[i])) for i in top_indices if scores[i] > 0]


# ── Stage 3: Reciprocal Rank Fusion ─────────────────────────────────────────

def _rrf_merge(
    ranked_lists: list[list[tuple[str, float]]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """
    Merge multiple ranked lists using Reciprocal Rank Fusion.
    RRF score = sum(1 / (k + rank_i)) across all lists.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ── Stage 4: Cross-Encoder Reranking ────────────────────────────────────────

def _rerank(query: str, candidates: list[dict]) -> list[dict]:
    """Cross-encoder reranking: score (query, passage) pairs directly."""
    if not candidates:
        return []
    reranker = get_reranker()
    pairs = [(query, c["content"]) for c in candidates]
    scores = reranker.predict(pairs)
    for c, score in zip(candidates, scores):
        c["rerank_score"] = float(score)
    return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)


def _compress_chunk(query: str, content: str) -> str:
    """
    Contextual compression: extract only the query-relevant sentences.
    Uses simple overlap scoring (avoids extra LLM call for speed).
    """
    query_words = set(query.lower().split())
    sentences = [s.strip() for s in content.split(". ") if s.strip()]
    scored = []
    for sent in sentences:
        overlap = len(query_words & set(sent.lower().split()))
        scored.append((sent, overlap))
    # Keep sentences with any overlap, or top 3 if none
    relevant = [s for s, score in scored if score > 0]
    if not relevant:
        relevant = [s for s, _ in scored[:3]]
    return ". ".join(relevant[:5])  # max 5 sentences


# ── Main Retrieval Function ──────────────────────────────────────────────────

def retrieve(
    query: str,
    doc_id: str | None = None,
    top_k_retrieve: int | None = None,
    top_k_final: int | None = None,
    use_hyde: bool = True,
    use_multi_query: bool = True,
    use_reranker: bool = True,
) -> list[RetrievedChunk]:
    """
    Full 4-stage hybrid retrieval pipeline.

    Args:
        query:          User question
        doc_id:         Restrict to specific document (None = all docs)
        top_k_retrieve: Candidates from hybrid retrieval (default 20)
        top_k_final:    After reranking (default 5)
        use_hyde:       Enable HyDE query expansion
        use_multi_query: Enable multi-query paraphrases
        use_reranker:   Enable cross-encoder reranking
    """
    top_k_retrieve = top_k_retrieve or settings.top_k_retrieve
    top_k_final = top_k_final or settings.top_k_rerank

    chroma = get_chroma()
    embedder = get_embedder()
    collection = chroma.get_or_create_collection("financegpt_documents")

    # Build ChromaDB where filter
    where = {"is_parent": "false"}  # only retrieve children, return parent context
    if doc_id:
        where = {"$and": [where, {"doc_id": doc_id}]}

    # Fetch ALL child chunks for BM25 (needed for sparse retrieval)
    all_results = collection.get(where=where, include=["documents", "metadatas"])
    all_docs = [
        {"id": id_, "content": doc, "metadata": meta}
        for id_, doc, meta in zip(
            all_results["ids"], all_results["documents"], all_results["metadatas"]
        )
    ]

    if not all_docs:
        logger.warning("No chunks found in ChromaDB for retrieval")
        return []

    # Stage 1: Query expansion
    queries = [query]
    if use_hyde:
        try:
            hyde_doc = _generate_hyde_document(query)
            queries.append(hyde_doc)
            logger.debug("HyDE document generated")
        except Exception as e:
            logger.warning(f"HyDE failed: {e}")

    if use_multi_query:
        try:
            paraphrases = _generate_query_paraphrases(query)
            queries.extend(paraphrases)
            logger.debug(f"Generated {len(paraphrases)} query paraphrases")
        except Exception as e:
            logger.warning(f"Multi-query failed: {e}")

    all_ranked_lists: list[list[tuple[str, float]]] = []

    # Stage 2a: Dense retrieval for each query variant
    for q in queries:
        q_embedding = embedder.encode(q).tolist()
        dense_results = collection.query(
            query_embeddings=[q_embedding],
            n_results=min(top_k_retrieve, len(all_docs)),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        ranked = [
            (id_, 1.0 - dist)  # cosine distance → similarity
            for id_, dist in zip(
                dense_results["ids"][0], dense_results["distances"][0]
            )
        ]
        all_ranked_lists.append(ranked)

    # Stage 2b: BM25 sparse retrieval on original query
    bm25_ranked = _bm25_retrieve(query, all_docs, top_k_retrieve)
    all_ranked_lists.append(bm25_ranked)

    # Stage 3: RRF merge
    rrf_scores = _rrf_merge(all_ranked_lists)
    top_ids = {id_ for id_, _ in rrf_scores[:top_k_retrieve]}

    # Build candidate dicts
    id_to_doc = {d["id"]: d for d in all_docs}
    id_to_rrf = dict(rrf_scores)
    candidates = [
        {**id_to_doc[id_], "rrf_score": id_to_rrf[id_]}
        for id_ in top_ids
        if id_ in id_to_doc
    ]

    # Stage 4: Cross-encoder reranking
    if use_reranker and candidates:
        candidates = _rerank(query, candidates)
        final = candidates[:top_k_final]
    else:
        final = sorted(candidates, key=lambda x: x["rrf_score"], reverse=True)[:top_k_final]

    # Contextual compression + parent context upgrade
    retrieved: list[RetrievedChunk] = []
    for c in final:
        meta = c["metadata"]
        parent_id = meta.get("parent_id", "")

        # If child has a parent, fetch parent content for richer context
        content = c["content"]
        if parent_id:
            try:
                parent_result = collection.get(ids=[parent_id], include=["documents"])
                if parent_result["documents"]:
                    content = parent_result["documents"][0]
            except Exception:
                pass

        compressed = _compress_chunk(query, c["content"])

        retrieved.append(RetrievedChunk(
            id=c["id"],
            content=content,
            page_number=int(meta.get("page", 0)),
            section=meta.get("section", ""),
            chunk_type=meta.get("chunk_type", "text"),
            doc_id=meta.get("doc_id", ""),
            parent_id=parent_id,
            score=c.get("rerank_score", c["rrf_score"]),
            rrf_score=c["rrf_score"],
            compressed_content=compressed,
        ))

    logger.info(
        f"Retrieved {len(retrieved)} chunks for query '{query[:50]}...' "
        f"(HyDE={use_hyde}, multiQ={use_multi_query}, rerank={use_reranker})"
    )
    return retrieved
