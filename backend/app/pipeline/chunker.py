"""
Sub-system 1: Semantic + Hierarchical Chunker
Builds parent-child chunk tree:
  - Parent: full section (~1024 tokens)
  - Child: focused passage (~512 tokens, overlapping)
Retrieval uses child chunks; context window uses parent.
"""

import re
import logging
from dataclasses import dataclass, field

from app.config import settings
from app.pipeline.parser import ParsedChunk

logger = logging.getLogger(__name__)


@dataclass
class HierarchicalChunk:
    id: str                        # deterministic: doc_id + page + index
    content: str
    page_number: int
    section: str
    chunk_type: str
    quality_score: float
    token_count: int
    parent_id: str | None = None   # None = this IS a parent chunk
    image_bytes: bytes | None = None
    metadata: dict = field(default_factory=dict)


def _approx_tokens(text: str) -> int:
    """Approximate token count (1 token ≈ 4 chars for English text)."""
    return max(1, len(text) // 4)


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentences using basic regex (avoids heavy NLP deps)."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


def _merge_sentences(sentences: list[str], max_tokens: int, overlap_tokens: int) -> list[str]:
    """Merge sentences into chunks respecting max_tokens with overlap."""
    chunks = []
    current: list[str] = []
    current_tokens = 0

    for sent in sentences:
        sent_tokens = _approx_tokens(sent)
        if current_tokens + sent_tokens > max_tokens and current:
            chunks.append(" ".join(current))
            # overlap: keep last N tokens worth of sentences
            overlap_sents = []
            overlap_count = 0
            for s in reversed(current):
                if overlap_count + _approx_tokens(s) > overlap_tokens:
                    break
                overlap_sents.insert(0, s)
                overlap_count += _approx_tokens(s)
            current = overlap_sents
            current_tokens = overlap_count
        current.append(sent)
        current_tokens += sent_tokens

    if current:
        chunks.append(" ".join(current))

    return chunks


def build_hierarchical_chunks(
    parsed_chunks: list[ParsedChunk],
    doc_id: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[HierarchicalChunk]:
    """
    Build parent-child hierarchy:
    - Group parsed chunks by section → parent
    - Split each section into child chunks
    - Tables and chart descriptions stay as single chunks (no splitting)
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap
    parent_size = chunk_size * 2  # parents are 2x child size

    result: list[HierarchicalChunk] = []
    section_groups: dict[str, list[ParsedChunk]] = {}

    # Group by section
    for pc in parsed_chunks:
        section_groups.setdefault(pc.section, []).append(pc)

    section_index = 0
    for section, pchunks in section_groups.items():
        # Tables and charts: keep as-is (no splitting), no parent
        for pc in pchunks:
            if pc.chunk_type in ("table", "chart_description"):
                chunk_id = f"{doc_id}_s{section_index}_special_{len(result)}"
                result.append(HierarchicalChunk(
                    id=chunk_id,
                    content=pc.content,
                    page_number=pc.page_number,
                    section=pc.section,
                    chunk_type=pc.chunk_type,
                    quality_score=pc.quality_score,
                    token_count=_approx_tokens(pc.content),
                    parent_id=None,
                    image_bytes=pc.image_bytes,
                    metadata=pc.metadata,
                ))

        # Text chunks: build parent then split into children
        text_chunks = [pc for pc in pchunks if pc.chunk_type == "text"]
        if not text_chunks:
            section_index += 1
            continue

        # Build parent: concatenate section text
        section_text = " ".join(pc.content for pc in text_chunks)
        parent_id = f"{doc_id}_s{section_index}_parent"
        parent_tokens = _approx_tokens(section_text)

        result.append(HierarchicalChunk(
            id=parent_id,
            content=section_text[:parent_size * 4],  # cap by chars
            page_number=text_chunks[0].page_number,
            section=section,
            chunk_type="text",
            quality_score=max(pc.quality_score for pc in text_chunks),
            token_count=min(parent_tokens, parent_size),
            parent_id=None,
        ))

        # Build children
        sentences = _split_into_sentences(section_text)
        child_texts = _merge_sentences(sentences, chunk_size, chunk_overlap)

        for child_index, child_text in enumerate(child_texts):
            if len(child_text.strip()) < 20:
                continue
            child_id = f"{doc_id}_s{section_index}_c{child_index}"
            # Estimate page number by position in section
            page_estimate = text_chunks[
                min(child_index, len(text_chunks) - 1)
            ].page_number

            result.append(HierarchicalChunk(
                id=child_id,
                content=child_text,
                page_number=page_estimate,
                section=section,
                chunk_type="text",
                quality_score=0.8,
                token_count=_approx_tokens(child_text),
                parent_id=parent_id,
            ))

        section_index += 1

    logger.info(
        f"Built {len(result)} hierarchical chunks for doc {doc_id} "
        f"({len([c for c in result if c.parent_id is None])} parents, "
        f"{len([c for c in result if c.parent_id])} children)"
    )
    return result
