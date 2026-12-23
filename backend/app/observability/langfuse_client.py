"""
Langfuse LLM Observability — traces every agent call with latency, tokens, cost.
Falls back gracefully if Langfuse keys are not configured.
"""

import logging
import time
from functools import wraps
from typing import Any, Callable

from app.config import settings

logger = logging.getLogger(__name__)

_langfuse = None


def get_langfuse():
    global _langfuse
    if _langfuse is not None:
        return _langfuse
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return None
    try:
        from langfuse import Langfuse
        _langfuse = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
        logger.info("Langfuse observability enabled")
        return _langfuse
    except Exception as e:
        logger.warning(f"Langfuse init failed: {e}")
        return None


def trace_llm_call(
    name: str,
    input_text: str,
    output_text: str,
    model: str,
    tokens_in: int,
    tokens_out: int,
    latency_ms: int,
    metadata: dict | None = None,
) -> None:
    """Record an LLM call in Langfuse."""
    lf = get_langfuse()
    if not lf:
        return
    try:
        trace = lf.trace(name=name, metadata=metadata or {})
        trace.generation(
            name=name,
            model=model,
            input=input_text[:2000],
            output=output_text[:2000],
            usage={"input": tokens_in, "output": tokens_out},
            metadata={"latency_ms": latency_ms},
        )
    except Exception as e:
        logger.debug(f"Langfuse trace failed: {e}")


def trace_retrieval(
    query: str,
    num_results: int,
    top_score: float,
    latency_ms: int,
) -> None:
    """Record a retrieval operation in Langfuse."""
    lf = get_langfuse()
    if not lf:
        return
    try:
        trace = lf.trace(name="retrieval")
        trace.span(
            name="hybrid_retrieval",
            input=query[:500],
            output=f"{num_results} chunks retrieved",
            metadata={"top_score": top_score, "latency_ms": latency_ms},
        )
    except Exception as e:
        logger.debug(f"Langfuse retrieval trace failed: {e}")
