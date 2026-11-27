from __future__ import annotations

import hmac
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from .evaluation import evaluate
from .rag import RAGPipeline, build_pipeline
from .schemas import AnswerResponse, DocType, EvalRequest, QueryRequest


def require_key(x_api_key: Optional[str] = Header(None)):
    """Optional shared-secret auth: enforced only if the API_KEY env var is set."""
    key = os.getenv("API_KEY")
    if key and not hmac.compare_digest(x_api_key or "", key):
        raise HTTPException(401, "Invalid or missing X-API-Key")


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.pipeline is None:
            app.state.pipeline = build_pipeline()
        yield

    app = FastAPI(title="Compliance RAG", version="1.0", lifespan=lifespan)
    app.state.pipeline = pipeline

    def pipe() -> RAGPipeline:
        return app.state.pipeline

    @app.get("/health")
    def health():
        p = pipe()
        return {"status": "ok", "documents": len(p.docs), "chunks": p.store.index.ntotal}

    @app.post("/documents", dependencies=[Depends(require_key)], status_code=201)
    async def upload(file: UploadFile = File(...), doc_type: DocType = Form("regulation")):
        p = pipe()
        limit = p.s.max_upload_mb * 1024 * 1024
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"File exceeds {p.s.max_upload_mb} MB")
        if not data.startswith(b"%PDF-"):
            raise HTTPException(415, "Only PDF files are accepted")
        try:
            return await run_in_threadpool(p.ingest, data, file.filename or "upload.pdf", doc_type)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/documents", dependencies=[Depends(require_key)])
    def list_documents():
        return pipe().list_documents()

    @app.delete("/documents/{doc_id}", dependencies=[Depends(require_key)])
    def delete_document(doc_id: str):
        if not pipe().delete(doc_id):
            raise HTTPException(404, "Unknown document")
        return {"deleted": doc_id}

    @app.post("/query", response_model=AnswerResponse, dependencies=[Depends(require_key)])
    def query(req: QueryRequest):
        return pipe().answer(req.question, req.doc_ids, req.top_k)

    @app.post("/questionnaires/{doc_id}/answer", dependencies=[Depends(require_key)])
    def answer_questionnaire(doc_id: str, kb_doc_ids: Optional[list[str]] = None):
        try:
            return pipe().answer_questionnaire(doc_id, kb_doc_ids)
        except KeyError:
            raise HTTPException(404, "Unknown questionnaire") from None

    @app.post("/evaluate", dependencies=[Depends(require_key)])
    def run_eval(req: EvalRequest):
        return evaluate(pipe(), req.items, req.k)

    return app


app = create_app()
