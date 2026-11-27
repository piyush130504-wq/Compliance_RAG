from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Settings:
    """All settings can be overridden by an upper-case env var of the same name."""

    data_dir: Path = Path("data")

    # Embeddings: "sentence-transformers" (production) | "hashing" (offline/tests)
    embedding_backend: str = "sentence-transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # LLM: "extractive" (no LLM, quotes sources) | "anthropic" | "hf"
    llm_backend: str = "extractive"
    llm_model: str = "claude-sonnet-5-5"  # or e.g. "Qwen/Qwen2.5-1.5B-Instruct" for hf
    llm_max_tokens: int = 700

    # Chunking (words)
    chunk_words: int = 180
    chunk_overlap: int = 40

    # Retrieval
    top_k: int = 5
    min_retrieval_score: float = 0.35  # cosine; calibrate with /evaluate

    # Guardrails
    min_grounding: float = 0.60        # fraction of answer content tokens found in cited sources
    max_question_chars: int = 2000
    max_upload_mb: int = 25
    max_questionnaire_items: int = 200

    @classmethod
    def from_env(cls) -> "Settings":
        kwargs = {}
        for f in dataclasses.fields(cls):
            raw = os.getenv(f.name.upper())
            if raw is not None:
                kwargs[f.name] = type(f.default)(raw)
        return cls(**kwargs)
