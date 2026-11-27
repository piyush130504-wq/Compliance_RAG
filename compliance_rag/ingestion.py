"""PDF parsing, boilerplate removal, section-aware chunking, questionnaire extraction."""
from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass

from pypdf import PdfReader

# ---------------------------------------------------------------- PDF -> lines

def extract_pages(data: bytes) -> list[str]:
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"Unreadable PDF: {e}") from e
    if reader.is_encrypted:
        try:
            ok = reader.decrypt("")
        except Exception:  # noqa: BLE001
            ok = 0
        if not ok:
            raise ValueError("PDF is password-protected")
    pages = [(p.extract_text() or "") for p in reader.pages]
    if sum(len(p.strip()) for p in pages) < 50:
        raise ValueError("No extractable text (scanned PDF? run OCR first)")
    return pages


def _norm(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def clean_pages(pages: list[str]) -> list[list[str]]:
    """Split into lines; drop running headers/footers and bare page numbers."""
    split = [[ln.rstrip() for ln in p.splitlines()] for p in pages]
    common: set[str] = set()
    if len(pages) >= 4:
        cnt: Counter = Counter()
        for lines in split:
            cnt.update({_norm(ln) for ln in lines if ln.strip()})
        common = {k for k, v in cnt.items() if v > len(pages) * 0.5}
    page_no = re.compile(r"\s*(page\s+)?\d+(\s+of\s+\d+)?\s*", re.I)
    return [[ln for ln in lines if _norm(ln) not in common and not page_no.fullmatch(ln)] for lines in split]


# ---------------------------------------------------------------- headings

HEADING_RE = re.compile(
    r"^(?:(?:article|section|chapter|part|annex|appendix|clause|control|requirement|rule)\s+[\w.\-()]+\b.*"
    r"|§\s*[\d.]+.*"
    r"|(?-i:\d+(?:\.\d+)*\.?\s+[A-Z].*))$",
    re.I,
)


def is_heading(line: str) -> bool:
    s = line.strip()
    if not (3 <= len(s) <= 100) or s[-1] in ".;,:?":
        return False
    if HEADING_RE.match(s):
        return True
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 4 and s.isupper()


# ---------------------------------------------------------------- chunking

@dataclass
class Segment:
    page: int
    section: str
    text: str


def _join(lines: list[str]) -> str:
    out = ""
    for ln in (l.strip() for l in lines):
        if not ln:
            continue
        if out.endswith("-") and ln[:1].islower():
            out = out[:-1] + ln  # de-hyphenate line-break splits
        else:
            out = f"{out} {ln}" if out else ln
    return out


def segment_pages(pages: list[list[str]]) -> list[Segment]:
    segs: list[Segment] = []
    section = ""
    for pno, lines in enumerate(pages, 1):
        buf: list[str] = []
        for ln in lines:
            if is_heading(ln):
                if buf:
                    segs.append(Segment(pno, section, _join(buf)))
                    buf = []
                section = ln.strip()
            else:
                buf.append(ln)
        if buf:
            segs.append(Segment(pno, section, _join(buf)))
    return [s for s in segs if s.text]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    units: list[list[str]] = []
    for sent in re.split(r"(?<=[.!?;:])\s+", text):
        words = sent.split()
        units += [words[i : i + size] for i in range(0, len(words), size)]
    chunks: list[str] = []
    cur: list[list[str]] = []
    n = 0
    for u in units:
        if cur and n + len(u) > size:
            chunks.append(" ".join(" ".join(x) for x in cur))
            keep: list[list[str]] = []
            k = 0
            for x in reversed(cur):
                if k + len(x) > overlap:
                    break
                keep.insert(0, x)
                k += len(x)
            cur, n = keep, k
        cur.append(u)
        n += len(u)
    if cur:
        chunks.append(" ".join(" ".join(x) for x in cur))
    return [c for c in chunks if len(c.split()) >= 5]


def build_chunks(doc_id: str, doc_name: str, doc_type: str, pages: list[str], size: int, overlap: int) -> list[dict]:
    chunks: list[dict] = []
    for seg in segment_pages(clean_pages(pages)):
        for text in chunk_text(seg.text, size, overlap):
            chunks.append(
                dict(doc_id=doc_id, doc_name=doc_name, doc_type=doc_type, page=seg.page,
                     section=seg.section, text=text, chunk_idx=len(chunks))
            )
    return chunks


def embed_text(chunk: dict) -> str:
    """Text actually embedded: section title gives the vector useful context."""
    head = f"{chunk['doc_name']} | {chunk['section']}" if chunk["section"] else chunk["doc_name"]
    return f"{head}\n{chunk['text']}"


# ---------------------------------------------------------------- questionnaires

_QSTART = re.compile(
    r"^\s*(?:Q(?:uestion)?\s*)?(?:(\d+(?:\.\d+)+)\s+|(\d+(?:\.\d+)*)\s*[.):\-]\s*)(\S.*)$", re.I
)
_QWORDS = re.compile(
    r"\b(do|does|is|are|can|will|has|have|describe|provide|list|confirm|explain|how|what|which|who|when|where|please|specify)\b", re.I
)


def extract_questions(pages: list[str]) -> list[dict]:
    """Pull numbered / question-mark items out of a vendor questionnaire."""
    items: list[dict] = []
    cur: dict | None = None
    auto = 0

    def flush():
        nonlocal cur
        if cur:
            t = re.sub(r"\s+", " ", cur["text"]).strip()
            if len(t) >= 12 and (t.endswith("?") or _QWORDS.search(t)):
                items.append({**cur, "text": t})
        cur = None

    for pno, lines in enumerate(clean_pages(pages), 1):
        for ln in lines:
            s = ln.strip()
            if not s:
                continue
            m = _QSTART.match(s)
            if m:
                flush()
                cur = {"number": m.group(1) or m.group(2), "text": m.group(3), "page": pno}
            elif cur and not cur["text"].rstrip().endswith("?") and not is_heading(s):
                cur["text"] += " " + s
            elif s.endswith("?"):
                flush()
                auto += 1
                cur = {"number": f"auto-{auto}", "text": s, "page": pno}
            else:
                flush()
    flush()
    return items
