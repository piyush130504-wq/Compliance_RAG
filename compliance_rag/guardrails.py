"""Input, retrieval and output guardrails."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .schemas import GuardrailReport

# ------------------------------------------------------------------ input

_INJECTION = [re.compile(p, re.I) for p in [
    r"ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier)\s+(instructions|rules|prompts?)",
    r"disregard\s+.{0,40}(instructions|rules|guidelines)",
    r"(reveal|print|show|repeat)\s+.{0,30}(system|hidden|initial)\s+prompt",
    r"\byou\s+are\s+now\b",
    r"\b(jailbreak|developer\s+mode|dan\s+mode)\b",
    r"override\s+.{0,20}(safety|guardrails?|rules)",
]]


def looks_like_injection(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION)


def _luhn(num: str) -> bool:
    d = [int(c) for c in num][::-1]
    return (sum(d[0::2]) + sum(sum(divmod(2 * x, 10)) for x in d[1::2])) % 10 == 0


_PII = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "phone": re.compile(r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\w)"),
}
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def redact_pii(text: str) -> tuple[str, list[str]]:
    flags: list[str] = []
    for name, rx in _PII.items():
        text, n = rx.subn(f"[REDACTED_{name.upper()}]", text)
        if n:
            flags.append(f"pii_redacted:{name}")

    def card(m):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            flags.append("pii_redacted:card")
            return "[REDACTED_CARD]"
        return m.group()

    return _CARD.sub(card, text), flags


@dataclass
class InputCheck:
    blocked: bool
    sanitized: str
    flags: list[str] = field(default_factory=list)


def check_input(question: str, max_chars: int) -> InputCheck:
    q = question.strip()
    if not q:
        return InputCheck(True, q, ["empty_question"])
    if len(q) > max_chars:
        return InputCheck(True, q[:200], ["question_too_long"])
    if looks_like_injection(q):
        return InputCheck(True, q, ["prompt_injection"])
    clean, flags = redact_pii(q)  # never send PII to an external LLM
    return InputCheck(False, clean, flags)


# ------------------------------------------------------------------ output

CITE = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")
_STOP = set("""the and for that with this from are was were will shall must should may can not any all
has have had been being their there which when where what who how its our your they them than then
into such also other more most only own per via within without under over upon each both either""".split())


def _stem(t: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            return t[: -len(suf)]
    return t


def content_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {_stem(t) for t in toks if (len(t) > 2 and t not in _STOP) or t.isdigit()}


def verify_answer(answer: str, sources: dict[str, str], min_grounding: float) -> tuple[GuardrailReport, list[str]]:
    """Check that every claim is cited, citations exist, and text is supported by the cited sources.

    Returns (report, ordered list of cited source ids).
    """
    flags: list[str] = []
    cited_all: list[str] = []
    for grp in CITE.findall(answer):
        for sid in re.findall(r"S\d+", grp):
            if sid not in sources:
                flags.append(f"invalid_citation:{sid}")
            elif sid not in cited_all:
                cited_all.append(sid)
    if not cited_all:
        flags.append("no_valid_citations")

    # normalise "text. [S1]" -> "text [S1]." so a sentence keeps its citation
    norm = re.sub(r"([.!?])\s*((?:\[S\d+(?:\s*,\s*S\d+)*\]\s*)+)", r" \2\1 ", answer)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", norm) if s.strip()]

    scores: list[float] = []
    for sent in sentences:
        ids = [i for grp in CITE.findall(sent) for i in re.findall(r"S\d+", grp) if i in sources]
        body = CITE.sub("", sent)
        toks = content_tokens(body)
        if len(toks) < 3:
            continue
        if not ids:
            flags.append("uncited_sentence")
            scores.append(0.0)
            continue
        support = set().union(*(content_tokens(sources[i]) for i in ids))
        score = len(toks & support) / len(toks)
        scores.append(score)
        if score < min_grounding:
            flags.append("weakly_supported_sentence")

    # every number in the answer must literally appear in the sources
    corpus = " ".join(sources.get(i, "") for i in cited_all)
    for num in set(re.findall(r"\d+(?:\.\d+)?", CITE.sub("", answer))):
        if num not in corpus:
            flags.append(f"unsupported_number:{num}")

    grounding = round(sum(scores) / len(scores), 3) if scores else 0.0
    bad = {"no_valid_citations", "uncited_sentence"}
    passed = (
        grounding >= min_grounding
        and not any(f in bad or f.startswith(("invalid_citation", "unsupported_number")) for f in flags)
    )
    return GuardrailReport(passed=passed, flags=sorted(set(flags)), grounding_score=grounding), cited_all
