"""
Sub-system 5: Redis Semantic Cache
Before hitting the LLM, check if a semantically similar question was answered recently.
Similarity threshold: cosine > 0.92 (very high — only near-identical questions hit cache).
Saves token cost and latency for repeated queries.
"""

import json
import hashlib
import logging
import time
from typing import Any, Optional

import numpy as np
import redis

from app.config import settings
from app.pipeline.ingester import get_embedder

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 3600   # 1 hour
SIMILARITY_THRESHOLD = 0.92
CACHE_KEY_PREFIX = "fgpt:cache:"
STATS_KEY = "fgpt:cache:stats"

_redis_client: Optional[redis.Redis] = None


def get_redis() -> redis.Redis:
    global _redis_client
    if _redis_client is None:
        _redis_client = redis.from_url(settings.redis_url, decode_responses=False)
    return _redis_client


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    a_arr, b_arr = np.array(a), np.array(b)
    return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr) + 1e-9))


def _query_embedding_key(query: str) -> str:
    return CACHE_KEY_PREFIX + "emb:" + hashlib.md5(query.encode()).hexdigest()


def _update_stats(hit: bool) -> None:
    r = get_redis()
    try:
        field = "hits" if hit else "misses"
        r.hincrby(STATS_KEY, field, 1)
        r.hincrby(STATS_KEY, "total", 1)
    except Exception:
        pass


def cache_lookup(query: str) -> dict | None:
    """
    Look up a semantically similar cached response.
    Returns the cached result dict if similarity > threshold, else None.
    """
    r = get_redis()
    embedder = get_embedder()
    q_embedding = embedder.encode(query).tolist()

    try:
        # Scan all cached embeddings for similarity
        keys = list(r.scan_iter(CACHE_KEY_PREFIX + "emb:*"))
        best_sim = 0.0
        best_key = None

        for key in keys:
            raw = r.get(key)
            if not raw:
                continue
            cached = json.loads(raw)
            sim = _cosine_similarity(q_embedding, cached["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_key = cached.get("result_key")

        if best_sim >= SIMILARITY_THRESHOLD and best_key:
            cached_result = r.get(best_key)
            if cached_result:
                result = json.loads(cached_result)
                result["_cache_hit"] = True
                result["_cache_similarity"] = round(best_sim, 4)
                _update_stats(hit=True)
                logger.info(f"Cache HIT (sim={best_sim:.3f}) for: '{query[:50]}'")
                return result

    except Exception as e:
        logger.warning(f"Cache lookup failed: {e}")

    _update_stats(hit=False)
    return None


def cache_store(query: str, result: dict) -> None:
    """Store a query result in the semantic cache."""
    # Never cache empty or failed responses
    if not result.get("answer", "").strip():
        logger.info("Skipping cache store — empty answer")
        return
    r = get_redis()
    embedder = get_embedder()
    q_embedding = embedder.encode(query).tolist()

    result_key = CACHE_KEY_PREFIX + "result:" + hashlib.md5(query.encode()).hexdigest()
    emb_key = _query_embedding_key(query)

    try:
        # Store result
        r.setex(result_key, CACHE_TTL_SECONDS, json.dumps(result))

        # Store embedding → result_key mapping
        r.setex(emb_key, CACHE_TTL_SECONDS, json.dumps({
            "query":      query,
            "embedding":  q_embedding,
            "result_key": result_key,
            "stored_at":  time.time(),
        }))

        logger.info(f"Cached response for: '{query[:50]}'")
    except Exception as e:
        logger.warning(f"Cache store failed: {e}")


def get_cache_stats() -> dict:
    """Return cache hit/miss statistics."""
    r = get_redis()
    try:
        stats = r.hgetall(STATS_KEY)
        total = int(stats.get(b"total", 0))
        hits  = int(stats.get(b"hits", 0))
        return {
            "total_queries": total,
            "cache_hits":    hits,
            "cache_misses":  total - hits,
            "hit_rate_pct":  round(hits / total * 100, 1) if total > 0 else 0.0,
            "estimated_cost_saved_usd": round(hits * 0.001, 4),  # ~$0.001 per haiku call
        }
    except Exception:
        return {"total_queries": 0, "cache_hits": 0, "hit_rate_pct": 0.0}
