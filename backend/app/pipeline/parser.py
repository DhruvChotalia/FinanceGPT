"""
Sub-system 1: Document Intelligence Pipeline — Parser
Handles PDF, DOCX, TXT with structure preservation, table extraction,
image extraction, and quality scoring per chunk.
"""

import io
import re
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pymupdf as fitz  # PyMuPDF
import pdfplumber
from PIL import Image

logger = logging.getLogger(__name__)

SCANNED_TEXT_THRESHOLD = 50  # chars per page below this = likely scanned


@dataclass
class ParsedChunk:
    content: str
    page_number: int
    section: str
    chunk_type: str          # "text" | "table" | "chart_description"
    quality_score: float     # 0.0 – 1.0
    image_bytes: Optional[bytes] = None  # for chart chunks before Claude Vision
    metadata: dict = field(default_factory=dict)


@dataclass
class ParsedDocument:
    filename: str
    page_count: int
    is_scanned: bool
    company: str
    report_type: str
    fiscal_year: str
    chunks: list[ParsedChunk]
    raw_text_preview: str    # first 500 chars for metadata extraction


def _detect_section(text: str, current_section: str) -> str:
    """Detect section headers using common financial report patterns."""
    header_patterns = [
        r"^(MANAGEMENT['\u2019]S DISCUSSION|MD&A)",
        r"^(FINANCIAL STATEMENTS|CONSOLIDATED)",
        r"^(NOTES TO|NOTE \d+)",
        r"^(RISK FACTORS|RISK MANAGEMENT)",
        r"^(BUSINESS OVERVIEW|COMPANY OVERVIEW)",
        r"^(LETTER TO SHAREHOLDERS|CHAIRMAN)",
        r"^(\d+\.\s+[A-Z][A-Z\s]{5,}$)",
        r"^([A-Z][A-Z\s]{10,})$",
    ]
    stripped = text.strip()
    if len(stripped) < 100:
        for pattern in header_patterns:
            if re.match(pattern, stripped, re.IGNORECASE):
                return stripped[:80]
    return current_section


def _quality_score(text: str) -> float:
    """Score chunk quality: penalize very short, all-caps noise, page numbers."""
    if len(text) < 30:
        return 0.1
    if re.fullmatch(r"[\d\s\-–|]+", text):
        return 0.1
    alpha_ratio = sum(c.isalpha() for c in text) / max(len(text), 1)
    score = min(1.0, alpha_ratio * 1.5)
    if len(text) < 100:
        score *= 0.6
    return round(score, 3)


def _extract_tables_from_page(page, page_num: int, section: str) -> list[ParsedChunk]:
    """Extract tables as structured text chunks using pdfplumber."""
    chunks = []
    try:
        tables = page.extract_tables()
        for table in tables:
            if not table or len(table) < 2:
                continue
            rows = []
            for row in table:
                cleaned = [str(cell or "").strip() for cell in row]
                if any(cleaned):
                    rows.append(" | ".join(cleaned))
            table_text = "\n".join(rows)
            if len(table_text) > 50:
                chunks.append(ParsedChunk(
                    content=f"[TABLE]\n{table_text}",
                    page_number=page_num,
                    section=section,
                    chunk_type="table",
                    quality_score=0.85,
                ))
    except Exception as e:
        logger.debug(f"Table extraction failed on page {page_num}: {e}")
    return chunks


def _extract_charts_from_page(pdf_page, page_num: int, section: str) -> list[ParsedChunk]:
    """Extract chart/image blocks from PDF page as raw image bytes for Claude Vision."""
    chunks = []
    try:
        image_list = pdf_page.get_images(full=True)
        for img_index, img_info in enumerate(image_list):
            xref = img_info[0]
            base_image = pdf_page.parent.extract_image(xref)
            img_bytes = base_image["image"]
            img_ext = base_image["ext"]

            # Filter out tiny images (icons, logos) — only keep charts (>5KB)
            if len(img_bytes) < 5000:
                continue

            img = Image.open(io.BytesIO(img_bytes))
            w, h = img.size
            if w < 100 or h < 100:
                continue

            chunks.append(ParsedChunk(
                content="[CHART — pending Claude Vision analysis]",
                page_number=page_num,
                section=section,
                chunk_type="chart_description",
                quality_score=0.0,  # updated after Vision analysis
                image_bytes=img_bytes,
                metadata={"ext": img_ext, "width": w, "height": h},
            ))
    except Exception as e:
        logger.debug(f"Chart extraction failed on page {page_num}: {e}")
    return chunks


def parse_pdf(file_path: Path) -> ParsedDocument:
    """
    Full PDF parsing pipeline:
    1. Detect scanned vs text PDF
    2. Extract text with section tracking
    3. Extract tables (pdfplumber)
    4. Extract chart images (PyMuPDF)
    5. Score quality per chunk
    """
    logger.info(f"Parsing PDF: {file_path.name}")

    # Open with both libraries for different tasks
    fitz_doc = fitz.open(str(file_path))
    plumber_doc = pdfplumber.open(str(file_path))

    page_count = len(fitz_doc)
    all_chunks: list[ParsedChunk] = []
    current_section = "Introduction"
    total_chars = 0
    raw_preview = ""

    for page_num in range(page_count):
        fitz_page = fitz_doc[page_num]
        plumber_page = plumber_doc.pages[page_num]

        # Extract text via PyMuPDF (preserves reading order better)
        text = fitz_page.get_text("text")
        total_chars += len(text)

        if not raw_preview and len(text) > 100:
            raw_preview = text[:500]

        # Text chunks — split by double newline (paragraph-level)
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 20]
        for para in paragraphs:
            current_section = _detect_section(para, current_section)
            score = _quality_score(para)
            if score > 0.2:
                all_chunks.append(ParsedChunk(
                    content=para,
                    page_number=page_num + 1,
                    section=current_section,
                    chunk_type="text",
                    quality_score=score,
                ))

        # Table chunks
        all_chunks.extend(_extract_tables_from_page(plumber_page, page_num + 1, current_section))

        # Chart image chunks
        all_chunks.extend(_extract_charts_from_page(fitz_page, page_num + 1, current_section))

    is_scanned = (total_chars / max(page_count, 1)) < SCANNED_TEXT_THRESHOLD

    fitz_doc.close()
    plumber_doc.close()

    # Auto-detect company + fiscal year from first page text
    company, report_type, fiscal_year = _extract_document_metadata(raw_preview)

    logger.info(
        f"Parsed {file_path.name}: {page_count} pages, {len(all_chunks)} chunks, "
        f"scanned={is_scanned}, company={company}"
    )

    return ParsedDocument(
        filename=file_path.name,
        page_count=page_count,
        is_scanned=is_scanned,
        company=company,
        report_type=report_type,
        fiscal_year=fiscal_year,
        chunks=all_chunks,
        raw_text_preview=raw_preview,
    )


def parse_docx(file_path: Path) -> ParsedDocument:
    """Parse DOCX — paragraphs + tables."""
    from docx import Document as DocxDocument
    logger.info(f"Parsing DOCX: {file_path.name}")

    doc = DocxDocument(str(file_path))
    all_chunks: list[ParsedChunk] = []
    current_section = "Introduction"
    page_num = 1

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        if para.style.name.startswith("Heading"):
            current_section = text[:80]
        score = _quality_score(text)
        if score > 0.2:
            all_chunks.append(ParsedChunk(
                content=text,
                page_number=page_num,
                section=current_section,
                chunk_type="text",
                quality_score=score,
            ))
        page_num += 1 if page_num % 40 == 0 else 0  # rough page estimate

    for table in doc.tables:
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            all_chunks.append(ParsedChunk(
                content=f"[TABLE]\n" + "\n".join(rows),
                page_number=page_num,
                section=current_section,
                chunk_type="table",
                quality_score=0.85,
            ))

    company, report_type, fiscal_year = _extract_document_metadata(
        all_chunks[0].content if all_chunks else ""
    )

    return ParsedDocument(
        filename=file_path.name,
        page_count=max(1, page_num),
        is_scanned=False,
        company=company,
        report_type=report_type,
        fiscal_year=fiscal_year,
        chunks=all_chunks,
        raw_text_preview=all_chunks[0].content[:500] if all_chunks else "",
    )


def _extract_document_metadata(text: str) -> tuple[str, str, str]:
    """Auto-detect company name, report type, and fiscal year from document text."""
    text_upper = text.upper()

    # Company detection
    company = "Unknown"
    company_patterns = {
        "TD Bank": ["TD BANK", "TORONTO-DOMINION", "THE TORONTO-DOMINION"],
        "RBC": ["ROYAL BANK OF CANADA", "RBC FINANCIAL"],
        "Apple": ["APPLE INC", "APPLE COMPUTER"],
        "Microsoft": ["MICROSOFT CORPORATION", "MICROSOFT CORP"],
        "CIBC": ["CANADIAN IMPERIAL BANK", "CIBC"],
        "Scotiabank": ["BANK OF NOVA SCOTIA", "SCOTIABANK"],
        "BMO": ["BANK OF MONTREAL", "BMO FINANCIAL"],
        "Sun Life": ["SUN LIFE FINANCIAL"],
        "Manulife": ["MANULIFE FINANCIAL", "MANUFACTURERS LIFE"],
    }
    for name, patterns in company_patterns.items():
        if any(p in text_upper for p in patterns):
            company = name
            break

    # Report type
    report_type = "document"
    if "ANNUAL REPORT" in text_upper:
        report_type = "annual_report"
    elif "10-K" in text_upper or "FORM 10-K" in text_upper:
        report_type = "10k"
    elif "QUARTERLY" in text_upper or "10-Q" in text_upper:
        report_type = "quarterly_report"
    elif "EARNINGS" in text_upper:
        report_type = "earnings_release"

    # Fiscal year
    fiscal_year = "Unknown"
    year_match = re.search(r"\b(20\d{2})\b", text)
    if year_match:
        fiscal_year = year_match.group(1)

    return company, report_type, fiscal_year


def parse_html(file_path: Path) -> ParsedDocument:
    """
    Parse SEC EDGAR HTML/HTM filings (including inline XBRL).
    Strips XBRL tags, decodes HTML entities, extracts readable text + tables
    with section detection.
    """
    from bs4 import BeautifulSoup
    import html

    logger.info(f"Parsing HTML: {file_path.name}")
    raw = file_path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(raw, "lxml")

    # Remove noise tags entirely
    for tag in soup(["script", "style", "head", "ix:header", "ix:hidden"]):
        tag.decompose()
    # Strip XBRL namespace tags but keep their text content
    for tag in soup.find_all(True):
        if ":" in tag.name:  # e.g. ix:nonfraction, ix:nonnumeric
            tag.unwrap()

    all_chunks: list[ParsedChunk] = []
    current_section = "Introduction"
    page_num = 1

    # Walk top-level block elements
    for elem in soup.find_all(["h1", "h2", "h3", "h4", "p", "table", "div"]):
        # Section headers
        if elem.name in ("h1", "h2", "h3", "h4"):
            text = html.unescape(elem.get_text(" ", strip=True))
            if text:
                current_section = text[:80]
            continue

        # Tables → pipe-separated rows
        if elem.name == "table":
            rows = []
            for tr in elem.find_all("tr"):
                cells = [html.unescape(td.get_text(" ", strip=True)) for td in tr.find_all(["td", "th"])]
                cells = [c for c in cells if c]
                if cells:
                    rows.append(" | ".join(cells))
            table_text = "\n".join(rows)
            if len(table_text) > 60 and len(rows) >= 2:
                all_chunks.append(ParsedChunk(
                    content=f"[TABLE — {current_section}]\n{table_text}",
                    page_number=page_num,
                    section=current_section,
                    chunk_type="table",
                    quality_score=0.9,
                ))
            continue

        # Regular text blocks (p, div with direct text)
        if elem.name in ("p", "div"):
            # Skip divs that are just wrappers (contain block children)
            if elem.name == "div" and elem.find(["p", "table", "h1", "h2", "h3", "h4"]):
                continue
            text = html.unescape(elem.get_text(" ", strip=True))
            # Normalise whitespace from XBRL non-breaking spaces
            text = re.sub(r"\s+", " ", text).strip()
            if len(text) < 20:
                continue
            current_section = _detect_section(text, current_section)
            score = _quality_score_financial(text)
            if score > 0.15:
                all_chunks.append(ParsedChunk(
                    content=text,
                    page_number=page_num,
                    section=current_section,
                    chunk_type="text",
                    quality_score=score,
                ))

    raw_preview = all_chunks[0].content[:500] if all_chunks else raw[:500]
    company, report_type, fiscal_year = _extract_document_metadata(raw_preview)
    # Try harder for company from full text if still Unknown
    if company == "Unknown":
        full_text = " ".join(c.content for c in all_chunks[:20])
        company, report_type, fiscal_year = _extract_document_metadata(full_text[:2000])

    logger.info(f"Parsed HTML {file_path.name}: {len(all_chunks)} chunks, company={company}")
    return ParsedDocument(
        filename=file_path.name,
        page_count=1,
        is_scanned=False,
        company=company,
        report_type=report_type,
        fiscal_year=fiscal_year,
        chunks=all_chunks,
        raw_text_preview=raw_preview,
    )


def _quality_score_financial(text: str) -> float:
    """Quality score that does NOT penalise financial numbers — tables must pass."""
    if len(text) < 20:
        return 0.1
    # Pure whitespace / separators
    if re.fullmatch(r"[\s\-–_=|]+", text):
        return 0.05
    # Has at least some alpha or $ or digits with context
    meaningful = sum(1 for c in text if c.isalpha() or c in "$%,.")
    ratio = meaningful / max(len(text), 1)
    score = min(1.0, ratio * 1.2 + 0.2)
    if len(text) < 60:
        score *= 0.7
    return round(score, 3)


def parse_document(file_path: Path) -> ParsedDocument:
    """Route to correct parser based on file extension."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(file_path)
    elif suffix in (".docx", ".doc"):
        return parse_docx(file_path)
    elif suffix in (".htm", ".html"):
        return parse_html(file_path)
    elif suffix == ".txt":
        # TXT: clean entities, detect sections properly
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        import html as html_mod
        text = html_mod.unescape(text)
        text = re.sub(r"\s+", " ", text)  # collapse XBRL whitespace
        # Split into paragraphs on sentence-ending punctuation + newline patterns
        paragraphs = re.split(r"\n{2,}", text)
        if len(paragraphs) == 1:
            # Probably one giant line (XBRL) — split into 1000-char windows
            paragraphs = [text[i:i+1000] for i in range(0, len(text), 800)]
        current_section = "Content"
        chunks = []
        for para in paragraphs:
            para = para.strip()
            if len(para) < 30:
                continue
            current_section = _detect_section(para, current_section)
            score = _quality_score_financial(para)
            if score > 0.15:
                chunks.append(ParsedChunk(
                    content=para,
                    page_number=1,
                    section=current_section,
                    chunk_type="text",
                    quality_score=score,
                ))
        raw_preview = chunks[0].content[:500] if chunks else text[:500]
        company, report_type, fiscal_year = _extract_document_metadata(raw_preview)
        return ParsedDocument(
            filename=file_path.name,
            page_count=1,
            is_scanned=False,
            company=company,
            report_type=report_type,
            fiscal_year=fiscal_year,
            chunks=chunks,
            raw_text_preview=raw_preview,
        )
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
