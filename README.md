# Compliance RAG

Upload regulatory PDFs / policies and vendor questionnaires, then ask compliance questions or auto-draft questionnaire answers. Every answer is grounded in retrieved passages and carries `[S#]` citations resolved to **document, page, section**. Unsupported answers are rejected, not returned.

```
PDF ─► pypdf ─► header/footer cleanup ─► section-aware chunks ─► sentence-transformers ─► FAISS
                                  └─ questionnaire ─► question extractor (stored, answered on demand)

question ─► input guard ─► FAISS top-k ─► score threshold + poisoned-chunk filter
         ─► LLM (cited sources only) ─► output guard (citations, grounding, numbers) ─► answer | abstain
```

## Quick start
```bash
pip install -r requirements-dev.txt
python -m pytest -q                       # offline tests (hashing embedder + extractive LLM)

# real run
export LLM_BACKEND=anthropic ANTHROPIC_API_KEY=...      # or LLM_BACKEND=hf LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct
uvicorn compliance_rag.api:app --port 8000              # docs at /docs

python -m compliance_rag.sample_data                    # writes sample PDFs + eval set into ./eval
curl -F file=@eval/acme_data_protection_policy.pdf -F doc_type=policy localhost:8000/documents
curl -F file=@eval/vendor_questionnaire.pdf -F doc_type=questionnaire localhost:8000/documents
curl -XPOST localhost:8000/query -H 'content-type: application/json' \
     -d '{"question":"How quickly must a breach be reported?"}'
curl -XPOST localhost:8000/questionnaires/<doc_id>/answer
```

## API
| Endpoint | Purpose |
|---|---|
| `POST /documents` (multipart `file`, `doc_type` = regulation\|policy\|questionnaire) | Ingest. Questionnaires are parsed into questions; others are chunked + indexed. Duplicate uploads are detected by content hash. |
| `GET /documents`, `DELETE /documents/{id}` | List / remove (vectors are removed from FAISS too) |
| `POST /query` `{question, doc_ids?, top_k?}` | Cited answer, confidence, guardrail report |
| `POST /questionnaires/{id}/answer` | Answers every question; abstentions are counted as `needs_human_review` |
| `POST /evaluate` `{items, k}` | Run the metrics below on a labelled set |
| `GET /health` | Liveness + corpus size |

Set `API_KEY` to require an `X-API-Key` header on everything except `/health`.

## How hallucinations are reduced
1. **Retrieval gate**: if nothing scores above `MIN_RETRIEVAL_SCORE`, abstain without calling the LLM.
2. **Constrained prompt**: answer only from numbered sources, cite every sentence, emit `INSUFFICIENT_EVIDENCE` if unsure, treat sources as untrusted.
3. **Output verification** (`guardrails.verify_answer`), strict mode: the answer is replaced by an abstention if
   - a citation id doesn't exist, there are no citations, or a sentence is uncited;
   - a sentence's content words aren't supported by its cited sources (`MIN_GROUNDING`);
   - any number in the answer doesn't literally appear in the cited text (catches wrong deadlines/limits).
4. **Citations returned** include page, section, and the source passage, so a reviewer can check in seconds.

## Guardrails
- **Input**: length cap, prompt-injection patterns (blocked), PII redaction (email, phone, SSN, Luhn-validated cards) before anything reaches an external LLM.
- **Retrieval**: chunks containing injection phrases are dropped (indirect injection via a poisoned PDF).
- **Upload**: PDF magic-bytes check, size limit, encrypted/scanned PDFs rejected with a clear error.
- **Output**: see above, plus a disclaimer field on every response.

## Evaluation (`compliance_rag/evaluation.py`)
JSONL items with `gold_evidence` (substrings a relevant chunk must contain, robust to re-chunking), `expected_keywords`, and `answerable`.

| Metric | Meaning |
|---|---|
| `hit@k`, `mrr`, `evidence_recall@k` | Retrieval quality (independent of the abstain threshold) |
| `faithfulness_grounding` | Mean lexical support of answer sentences by their cited sources |
| `citation_validity` | Answers whose citations all resolve to retrieved sources |
| `keyword_recall` | Expected facts present in the answer |
| `correct_abstain_rate` / `false_abstain_rate` | Abstains on unanswerable vs. wrongly abstains on answerable |

CI gate: `python -m compliance_rag.evaluation --data eval/sample_eval.jsonl` exits non-zero below thresholds.
Use it to calibrate `MIN_RETRIEVAL_SCORE` for your embedding model (bge-small is a reasonable start at 0.35) and to compare `LLM_BACKEND`s, including the `extractive` baseline.

## Configuration (env vars, see `config.py`)
`EMBEDDING_MODEL`, `LLM_BACKEND` (`extractive`|`anthropic`|`hf`), `LLM_MODEL`, `CHUNK_WORDS`, `CHUNK_OVERLAP`, `TOP_K`, `MIN_RETRIEVAL_SCORE`, `MIN_GROUNDING`, `DATA_DIR`, `MAX_UPLOAD_MB`, `API_KEY`.
Changing the embedding model requires re-ingesting (the store refuses to load a mismatched index).

## Known limitations / next steps
- Grounding is lexical, so it can't catch a subtle semantic reversal (e.g. "may" vs "must") that reuses the same words. Add an NLI model or LLM-as-judge pass for high-stakes use.
- No OCR; scanned PDFs are rejected. Tables and multi-column layouts may extract poorly (consider `pdfplumber`/Docling).
- FAISS flat index is exact and fine to ~10^5-10^6 chunks; switch to HNSW/IVF beyond that. Add a cross-encoder reranker (e.g. `bge-reranker-base`) if hit@k is high but MRR is low.
- Single-process state with a write lock. For multi-worker deployment, move metadata to Postgres and use a server-based vector DB (or Chroma).
- Questionnaire answering is sequential; parallelise or queue it for large questionnaires.
- Outputs are drafts for human review, not legal advice.
