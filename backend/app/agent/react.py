"""
Sub-system 3: ReAct Agent
Implements the Reasoning + Acting loop:
  Thought → Action → Observation → Thought → ... → Final Answer

Each step is recorded for the agent trace panel in the UI.
"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Generator

import anthropic

from app.config import settings
from app.agent.tools.search import document_search
from app.agent.tools.calculator import calculate_financial_metrics
from app.agent.tools.compare import compare_across_documents
from app.agent.tools.risk import detect_risk_signals
from app.agent.tools.trend import extract_trend

logger = logging.getLogger(__name__)

MAX_STEPS = 12  # prevent infinite loops


@dataclass
class TraceStep:
    step: int
    thought: str
    action: str
    action_input: dict
    observation: str
    tool_name: str


@dataclass
class AgentResult:
    answer: str
    citations: list[dict]
    trace: list[TraceStep]
    total_steps: int
    tokens_used: int


TOOL_DEFINITIONS = [
    {
        "name": "document_search",
        "description": (
            "Search financial documents using hybrid retrieval. Use this to find "
            "specific facts, figures, or passages from the loaded reports. "
            "Always search before attempting to calculate or compare."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query":  {"type": "string", "description": "Search query"},
                "doc_id": {"type": "string", "description": "Specific document ID (optional)"},
                "top_k":  {"type": "integer", "description": "Number of results (default 5)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "calculate_financial_metrics",
        "description": (
            "Compute financial ratios from retrieved context. "
            "Supported: revenue_growth, gross_margin, net_margin, roe, eps_growth, debt_to_equity. "
            "Always run document_search first to gather the context."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "context": {"type": "string", "description": "Retrieved financial text"},
                "metric":  {"type": "string", "description": "Metric to compute"},
            },
            "required": ["context", "metric"],
        },
    },
    {
        "name": "compare_across_documents",
        "description": (
            "Compare the same financial metric across two or more documents. "
            "Use when the question asks to compare companies or time periods."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "metric_query": {"type": "string"},
                "doc_ids":      {"type": "array", "items": {"type": "string"}},
            },
            "required": ["metric_query", "doc_ids"],
        },
    },
    {
        "name": "detect_risk_signals",
        "description": (
            "Scan retrieved text for financial red flags: going concern, material weakness, "
            "regulatory actions, credit downgrades, impairments, litigation. "
            "Use when asked about risks, red flags, or financial health."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "context": {"type": "string", "description": "Financial text to scan"},
            },
            "required": ["context"],
        },
    },
    {
        "name": "extract_trend",
        "description": (
            "Extract time-series data points for a financial metric and identify growth/decline trends. "
            "Use when asked about historical performance, year-over-year changes, or trends."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "context": {"type": "string", "description": "Financial text containing time-series data"},
                "metric":  {"type": "string", "description": "Metric to track (e.g. 'revenue', 'net income', 'EPS')"},
            },
            "required": ["context", "metric"],
        },
    },
]

SYSTEM_PROMPT = """You are FinanceGPT, an expert financial analyst with access to a database of financial reports.

STRICT GROUNDING RULES — follow these without exception:
1. NEVER use a number, figure, or statistic that does not appear verbatim in the retrieved context.
2. If a number is not in the retrieved context, say exactly: "I couldn't find this figure in the document."
3. Do NOT estimate, approximate, or recall figures from training data — only use what is retrieved.
4. Always call document_search before answering any factual question. Never answer from memory.
5. If the first search misses a table or figure, try ONE more search with a different query. After 2 searches on the same topic, answer with what you have — do not keep searching.
6. Cite the section name for every figure you use.
7. For comparisons across years, verify BOTH years' figures are in the retrieved context before stating them.
8. For calculations, write out the source numbers and the formula before giving the result.
9. After at most 3 tool calls total, synthesize your answer from what you have retrieved. Do not loop indefinitely.
10. Keep answers structured, professional, and concise.

You have access to: document_search, calculate_financial_metrics, compare_across_documents, detect_risk_signals, extract_trend"""


def _dispatch_tool(tool_name: str, tool_input: dict) -> str:
    """Execute the requested tool and return observation as string."""
    try:
        if tool_name == "document_search":
            result = document_search(**tool_input)
            return json.dumps(result, indent=2)

        elif tool_name == "calculate_financial_metrics":
            result = calculate_financial_metrics(**tool_input)
            return json.dumps(result, indent=2)

        elif tool_name == "compare_across_documents":
            result = compare_across_documents(**tool_input)
            return json.dumps(result, indent=2)

        elif tool_name == "detect_risk_signals":
            result = detect_risk_signals(**tool_input)
            return json.dumps(result, indent=2)

        elif tool_name == "extract_trend":
            result = extract_trend(**tool_input)
            return json.dumps(result, indent=2)

        else:
            return f"Unknown tool: {tool_name}"

    except Exception as e:
        logger.error(f"Tool {tool_name} failed: {e}")
        return f"Tool error: {str(e)}"


def run_agent(
    query: str,
    conversation_history: list[dict] | None = None,
    doc_id: str | None = None,
) -> AgentResult:
    """
    Run the ReAct agent loop.
    Uses Claude's native tool_use API for clean action parsing.
    """
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    messages = list(conversation_history or [])
    messages.append({"role": "user", "content": query})

    # Build dynamic system prompt — if a doc is pre-selected, tell the agent immediately
    system = SYSTEM_PROMPT
    if doc_id:
        system += (
            f"\n\nCONTEXT: The user has already selected document '{doc_id}' in the UI. "
            f"Always pass doc_id='{doc_id}' to document_search. "
            "Do NOT ask the user which document to use — it is already set."
        )

    trace: list[TraceStep] = []
    all_citations: list[dict] = []
    total_tokens = 0
    step = 0

    while step < MAX_STEPS:
        step += 1

        response = client.messages.create(
            model=settings.model,
            max_tokens=2048,
            temperature=0,
            system=system,
            tools=TOOL_DEFINITIONS,
            messages=messages,
        )

        total_tokens += response.usage.input_tokens + response.usage.output_tokens

        # Check if done (no tool calls)
        if response.stop_reason == "end_turn":
            answer = "".join(
                block.text for block in response.content
                if hasattr(block, "text")
            )
            return AgentResult(
                answer=answer,
                citations=all_citations,
                trace=trace,
                total_steps=step,
                tokens_used=total_tokens,
            )

        # Process tool calls
        messages.append({"role": "assistant", "content": response.content})
        tool_results = []

        for block in response.content:
            if block.type != "tool_use":
                continue

            tool_name  = block.name
            tool_input = block.input

            # Inject doc_id filter into search calls if provided
            if tool_name == "document_search" and doc_id and "doc_id" not in tool_input:
                tool_input["doc_id"] = doc_id

            logger.info(f"Step {step}: {tool_name}({list(tool_input.keys())})")
            observation = _dispatch_tool(tool_name, tool_input)

            # Extract citations from search results
            if tool_name == "document_search":
                try:
                    obs_data = json.loads(observation)
                    all_citations.extend(obs_data.get("citations", []))
                except Exception:
                    pass

            # Thought is the text before the tool call (if any)
            thought = "".join(
                b.text for b in response.content if hasattr(b, "text")
            )

            trace.append(TraceStep(
                step=step,
                thought=thought,
                action=tool_name,
                action_input=tool_input,
                observation=observation[:500],  # truncate for UI display
                tool_name=tool_name,
            ))

            tool_results.append({
                "type":        "tool_result",
                "tool_use_id": block.id,
                "content":     observation,
            })

        messages.append({"role": "user", "content": tool_results})

    # Fallback if max steps reached
    return AgentResult(
        answer="I reached the maximum reasoning steps. Here is what I found so far. Please try a more specific question.",
        citations=all_citations,
        trace=trace,
        total_steps=step,
        tokens_used=total_tokens,
    )


def stream_agent(
    query: str,
    conversation_history: list[dict] | None = None,
    doc_id: str | None = None,
) -> Generator[dict, None, None]:
    """
    Streaming version: yields SSE-compatible event dicts as the agent reasons.
    Events: {"type": "trace_step", "data": {...}} | {"type": "token", "data": "..."} | {"type": "done", "data": {...}}
    """
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    messages = list(conversation_history or [])
    messages.append({"role": "user", "content": query})

    system = SYSTEM_PROMPT
    if doc_id:
        system += (
            f"\n\nCONTEXT: The user has pre-selected document '{doc_id}' in the UI. "
            f"IMMEDIATELY call document_search with doc_id='{doc_id}' — do NOT ask the user which document to use."
        )

    trace: list[dict] = []
    all_citations: list[dict] = []
    total_tokens = 0
    step = 0

    while step < MAX_STEPS:
        step += 1

        response = client.messages.create(
            model=settings.model,
            max_tokens=2048,
            temperature=0,
            system=system,
            tools=TOOL_DEFINITIONS,
            messages=messages,
        )

        total_tokens += response.usage.input_tokens + response.usage.output_tokens

        if response.stop_reason == "end_turn":
            answer = "".join(
                block.text for block in response.content if hasattr(block, "text")
            )
            # Stream answer token by token (word-level for SSE demo)
            for word in answer.split(" "):
                yield {"type": "token", "data": word + " "}

            yield {"type": "done", "data": {
                "citations":   all_citations,
                "trace":       trace,
                "tokens_used": total_tokens,
            }}
            return

        messages.append({"role": "assistant", "content": response.content})
        tool_results = []

        for block in response.content:
            if block.type != "tool_use":
                continue

            tool_name  = block.name
            tool_input = block.input
            if tool_name == "document_search" and doc_id and "doc_id" not in tool_input:
                tool_input["doc_id"] = doc_id

            thought = "".join(b.text for b in response.content if hasattr(b, "text"))

            # Emit trace step to frontend BEFORE waiting for tool result
            yield {"type": "trace_step", "data": {
                "step":    step,
                "thought": thought,
                "action":  tool_name,
                "input":   tool_input,
            }}

            observation = _dispatch_tool(tool_name, tool_input)

            if tool_name == "document_search":
                try:
                    all_citations.extend(json.loads(observation).get("citations", []))
                except Exception:
                    pass

            trace.append({
                "step":        step,
                "thought":     thought,
                "action":      tool_name,
                "action_input": tool_input,
                "observation": observation[:500],
            })

            yield {"type": "observation", "data": {
                "step":        step,
                "tool":        tool_name,
                "observation": observation[:300],
            }}

            tool_results.append({
                "type":        "tool_result",
                "tool_use_id": block.id,
                "content":     observation,
            })

        messages.append({"role": "user", "content": tool_results})

    yield {"type": "done", "data": {
        "answer":    "Maximum reasoning steps reached.",
        "citations": all_citations,
        "trace":     trace,
        "tokens_used": total_tokens,
    }}
