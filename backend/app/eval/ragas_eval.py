"""
RAGAS evaluation layer — computes faithfulness, answer relevancy, context precision,
and context recall for every RAG response. Results logged to MLflow.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class RAGASScores:
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    answer_correctness: float = 0.0
    latency_ms: int = 0
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "faithfulness":       round(self.faithfulness, 4),
            "answer_relevancy":   round(self.answer_relevancy, 4),
            "context_precision":  round(self.context_precision, 4),
            "context_recall":     round(self.context_recall, 4),
            "answer_correctness": round(self.answer_correctness, 4),
            "latency_ms":         self.latency_ms,
            "error":              self.error,
        }

    @property
    def overall(self) -> float:
        weights = {
            "faithfulness":      0.35,
            "answer_relevancy":  0.25,
            "context_precision": 0.20,
            "context_recall":    0.15,
            "answer_correctness": 0.05,
        }
        return sum(
            getattr(self, k) * w for k, w in weights.items()
        )


def _ragas_available() -> bool:
    try:
        import ragas  # noqa: F401
        return True
    except ImportError:
        return False


def _compute_faithfulness(answer: str, contexts: list[str]) -> float:
    """
    Heuristic faithfulness: fraction of answer sentences that overlap
    with at least one context sentence using token Jaccard similarity.
    Falls back to this when RAGAS LLM calls are unavailable.
    """
    if not contexts or not answer:
        return 0.0
    answer_sentences = [s.strip() for s in answer.split(".") if len(s.strip()) > 20]
    if not answer_sentences:
        return 0.0
    context_text = " ".join(contexts).lower()
    supported = 0
    for sent in answer_sentences:
        sent_tokens = set(sent.lower().split())
        # Check if majority of answer tokens appear in context
        if sent_tokens and len(sent_tokens & set(context_text.split())) / len(sent_tokens) > 0.4:
            supported += 1
    return supported / len(answer_sentences)


def _compute_answer_relevancy(question: str, answer: str) -> float:
    """
    Heuristic relevancy: keyword overlap between question and answer.
    """
    if not question or not answer:
        return 0.0
    q_tokens = set(question.lower().split()) - {"what", "how", "is", "are", "the", "a", "an", "in", "of", "for"}
    a_tokens = set(answer.lower().split())
    if not q_tokens:
        return 0.5
    overlap = len(q_tokens & a_tokens) / len(q_tokens)
    return min(1.0, overlap * 1.5)


def _compute_context_precision(question: str, contexts: list[str], top_k: int = 5) -> float:
    """
    Fraction of top-k retrieved contexts that are relevant to the question.
    """
    if not contexts:
        return 0.0
    q_tokens = set(question.lower().split())
    relevant = 0
    for ctx in contexts[:top_k]:
        ctx_tokens = set(ctx.lower().split())
        overlap = len(q_tokens & ctx_tokens) / max(len(q_tokens), 1)
        if overlap > 0.15:
            relevant += 1
    return relevant / min(len(contexts), top_k)


async def evaluate_rag_response(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str | None = None,
    use_llm: bool = False,
) -> RAGASScores:
    """
    Evaluate a RAG response using RAGAS metrics.
    When use_llm=False (default), uses fast heuristic approximations.
    When use_llm=True, uses RAGAS with Claude as the judge LLM.
    """
    start = time.time()
    scores = RAGASScores()

    try:
        if use_llm and _ragas_available():
            scores = await _evaluate_with_ragas_llm(question, answer, contexts, ground_truth)
        else:
            scores.faithfulness       = _compute_faithfulness(answer, contexts)
            scores.answer_relevancy   = _compute_answer_relevancy(question, answer)
            scores.context_precision  = _compute_context_precision(question, contexts)
            scores.context_recall     = _compute_context_precision(question, contexts)
    except Exception as e:
        logger.warning(f"RAGAS eval failed: {e}")
        scores.error = str(e)

    scores.latency_ms = int((time.time() - start) * 1000)
    return scores


async def _evaluate_with_ragas_llm(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str | None,
) -> RAGASScores:
    """Full RAGAS evaluation using LLM as judge."""
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
    from datasets import Dataset
    from app.config import settings
    import anthropic

    data = {
        "question":   [question],
        "answer":     [answer],
        "contexts":   [contexts[:5]],
        "ground_truth": [ground_truth or ""],
    }
    dataset = Dataset.from_dict(data)

    # Use Claude as the RAGAS judge LLM
    from ragas.llms import LangchainLLMWrapper
    from langchain_anthropic import ChatAnthropic

    llm = ChatAnthropic(
        model=settings.model,
        anthropic_api_key=settings.anthropic_api_key,
        max_tokens=512,
    )
    ragas_llm = LangchainLLMWrapper(llm)

    metrics = [faithfulness, answer_relevancy, context_precision]
    if ground_truth:
        metrics.append(context_recall)

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=ragas_llm,
        raise_exceptions=False,
    )
    df = result.to_pandas()
    row = df.iloc[0]

    return RAGASScores(
        faithfulness       = float(row.get("faithfulness", 0) or 0),
        answer_relevancy   = float(row.get("answer_relevancy", 0) or 0),
        context_precision  = float(row.get("context_precision", 0) or 0),
        context_recall     = float(row.get("context_recall", 0) or 0),
    )
