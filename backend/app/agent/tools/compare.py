"""MultiDocCompareTool — retrieve the same metric from multiple documents and compare."""

import logging
from app.retrieval.retriever import retrieve

logger = logging.getLogger(__name__)


def compare_across_documents(metric_query: str, doc_ids: list[str]) -> dict:
    """
    Retrieve a metric from each specified document and return a structured comparison.
    E.g. compare_across_documents("net income 2024", ["doc_td", "doc_rbc"])
    """
    if len(doc_ids) < 2:
        return {"error": "Need at least 2 documents to compare."}

    comparison = {}
    for doc_id in doc_ids:
        chunks = retrieve(metric_query, doc_id=doc_id, top_k_final=3,
                          use_hyde=False, use_multi_query=False)
        if chunks:
            comparison[doc_id] = {
                "excerpt":    chunks[0].compressed_content or chunks[0].content[:300],
                "page":       chunks[0].page_number,
                "section":    chunks[0].section,
                "confidence": round(chunks[0].score, 3),
            }
        else:
            comparison[doc_id] = {"excerpt": "Not found in this document.", "confidence": 0.0}

    return {
        "metric":     metric_query,
        "comparison": comparison,
        "summary":    f"Compared '{metric_query}' across {len(doc_ids)} documents.",
    }
