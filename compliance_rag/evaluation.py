"""Retrieval + answer-quality metrics over a labelled question set.

Dataset (JSONL, one object per line):
  {"id": "q1", "question": "...", "answerable": true,
   "gold_evidence": ["within 72 hours"],       # substrings a relevant chunk must contain
   "expected_keywords": ["72 hours"]}          # substrings the answer should contain
Unanswerable items (answerable=false) measure whether the system abstains instead of guessing.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys

from .rag import RAGPipeline
from .schemas import EvalItem


def _n(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower())


def evaluate(pipe: RAGPipeline, items: list[EvalItem], k: int = 5) -> dict:
    rows = []
    for it in items:
        # retrieval is scored on raw top-k, independent of the abstention threshold
        srcs, _ = pipe.retrieve(it.question, top_k=k, apply_threshold=False)
        row = {"id": it.id, "answerable": it.answerable}
        if it.answerable and it.gold_evidence:
            texts = [_n(s.text) for s in srcs]
            gold = [_n(g) for g in it.gold_evidence]
            first = next((r for r, t in enumerate(texts, 1) if any(g in t for g in gold)), None)
            row["hit"] = first is not None
            row["rr"] = 1 / first if first else 0.0
            row["evidence_recall"] = sum(any(g in t for t in texts) for g in gold) / len(gold)
        ans = pipe.answer(it.question, top_k=k)
        row.update(abstained=ans.abstained, latency_ms=ans.latency_ms, flags=ans.guardrails.flags)
        if it.answerable:
            if not ans.abstained:
                row["grounding"] = ans.guardrails.grounding_score
                row["citation_valid"] = not any(f.startswith("invalid_citation") for f in ans.guardrails.flags) and bool(ans.citations)
                if it.expected_keywords:
                    a = _n(ans.answer)
                    row["keyword_recall"] = sum(_n(x) in a for x in it.expected_keywords) / len(it.expected_keywords)
        rows.append(row)

    def mean(key, subset=rows):
        v = [r[key] for r in subset if key in r and r[key] is not None]
        return round(st.mean(v), 3) if v else None

    ans_rows = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    metrics = {
        "n": len(rows),
        f"hit@{k}": mean("hit"),
        "mrr": mean("rr"),
        f"evidence_recall@{k}": mean("evidence_recall"),
        "faithfulness_grounding": mean("grounding"),
        "citation_validity": mean("citation_valid"),
        "keyword_recall": mean("keyword_recall"),
        "false_abstain_rate": round(sum(r["abstained"] for r in ans_rows) / len(ans_rows), 3) if ans_rows else None,
        "correct_abstain_rate": round(sum(r["abstained"] for r in unans) / len(unans), 3) if unans else None,
        "avg_latency_ms": mean("latency_ms"),
    }
    return {"metrics": metrics, "per_item": rows}


def main():
    from .rag import build_pipeline

    ap = argparse.ArgumentParser(description="Evaluate the RAG pipeline (CI gate)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--min-hit", type=float, default=0.8)
    ap.add_argument("--min-correct-abstain", type=float, default=0.8)
    a = ap.parse_args()
    items = [EvalItem(**json.loads(l)) for l in open(a.data) if l.strip()]
    res = evaluate(build_pipeline(), items, a.k)
    print(json.dumps(res["metrics"], indent=2))
    m = res["metrics"]
    ok = (m[f"hit@{a.k}"] or 0) >= a.min_hit and (m["correct_abstain_rate"] is None or m["correct_abstain_rate"] >= a.min_correct_abstain)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
