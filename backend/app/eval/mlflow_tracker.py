"""
MLflow experiment tracking — logs every RAG experiment run with:
- retrieval parameters (top_k, reranker, HyDE on/off)
- RAGAS metrics
- latency breakdown
- token counts
"""

import logging
import time
from contextlib import contextmanager
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)


def _get_client():
    try:
        import mlflow
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        return mlflow
    except Exception as e:
        logger.warning(f"MLflow not available: {e}")
        return None


@contextmanager
def rag_experiment_run(
    experiment_name: str = "financegpt-rag",
    run_name: str | None = None,
    params: dict | None = None,
):
    """
    Context manager for a single RAG experiment run.
    Yields a logger dict that callers update with metrics.
    Handles MLflow being unavailable gracefully.
    """
    mlflow = _get_client()
    if not mlflow:
        yield {}
        return

    try:
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name or f"run_{int(time.time())}") as run:
            if params:
                mlflow.log_params(params)
            metrics_collector: dict[str, Any] = {}
            yield metrics_collector
            # Log whatever the caller put in
            for k, v in metrics_collector.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k, v)
                else:
                    mlflow.set_tag(k, str(v))
    except Exception as e:
        logger.warning(f"MLflow run failed: {e}")
        yield {}


def log_rag_result(
    question: str,
    num_chunks: int,
    ragas_scores: dict,
    latency_ms: int,
    tokens_in: int,
    tokens_out: int,
    retrieval_params: dict | None = None,
    run_id: str | None = None,
) -> str | None:
    """Log a completed RAG result. Returns MLflow run_id if successful."""
    mlflow = _get_client()
    if not mlflow:
        return None

    try:
        mlflow.set_experiment("financegpt-rag")
        with mlflow.start_run() as run:
            mlflow.log_params({
                "num_chunks":     num_chunks,
                **(retrieval_params or {}),
            })
            mlflow.log_metrics({
                "faithfulness":       ragas_scores.get("faithfulness", 0),
                "answer_relevancy":   ragas_scores.get("answer_relevancy", 0),
                "context_precision":  ragas_scores.get("context_precision", 0),
                "context_recall":     ragas_scores.get("context_recall", 0),
                "latency_ms":         latency_ms,
                "tokens_in":          tokens_in,
                "tokens_out":         tokens_out,
            })
            mlflow.set_tag("question_preview", question[:200])
            return run.info.run_id
    except Exception as e:
        logger.warning(f"MLflow log failed: {e}")
        return None


def get_experiment_summary(experiment_name: str = "financegpt-rag") -> dict:
    """Return summary stats for an experiment (avg metrics across runs)."""
    mlflow = _get_client()
    if not mlflow:
        return {"error": "MLflow not configured"}

    try:
        from mlflow.tracking import MlflowClient
        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        experiment = client.get_experiment_by_name(experiment_name)
        if not experiment:
            return {"runs": 0}

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=100,
        )
        if not runs:
            return {"runs": 0}

        metrics_keys = ["faithfulness", "answer_relevancy", "context_precision", "latency_ms"]
        totals: dict[str, float] = {k: 0.0 for k in metrics_keys}
        count = len(runs)
        for run in runs:
            for k in metrics_keys:
                totals[k] += run.data.metrics.get(k, 0)

        return {
            "runs":    count,
            "avg":     {k: round(v / count, 4) for k, v in totals.items()},
            "best_run": runs[0].info.run_id if runs else None,
        }
    except Exception as e:
        logger.warning(f"MLflow summary failed: {e}")
        return {"error": str(e)}
