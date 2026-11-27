from __future__ import annotations

import re
from typing import Protocol

ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"


class LLM(Protocol):
    def generate(self, system: str, user: str, *, question: str, sources: list) -> str: ...


class AnthropicLLM:
    def __init__(self, model: str, max_tokens: int):
        from anthropic import Anthropic  # reads ANTHROPIC_API_KEY

        self.client, self.model, self.max_tokens = Anthropic(), model, max_tokens

    def generate(self, system, user, *, question, sources):
        resp = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in resp.content if b.type == "text").strip()


class HFLLM:
    """Local open-weights chat model via transformers (greedy decoding for reproducibility)."""

    def __init__(self, model: str, max_tokens: int):
        from transformers import pipeline

        self.pipe = pipeline("text-generation", model=model, device_map="auto")
        self.max_tokens = max_tokens

    def generate(self, system, user, *, question, sources):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        out = self.pipe(msgs, max_new_tokens=self.max_tokens, do_sample=False, return_full_text=False)
        return out[0]["generated_text"].strip()


_W = re.compile(r"[a-z0-9]+")


class ExtractiveLLM:
    """No-LLM baseline: returns the best-matching source sentences verbatim, with citations.

    Zero hallucination by construction - useful as a fallback, a CI backend, and a baseline
    to compare generative models against in /evaluate.
    """

    def generate(self, system, user, *, question, sources):
        q = {w for w in _W.findall(question.lower()) if len(w) > 3}
        scored = []
        for s in sources:
            for sent in re.split(r"(?<=[.!?])\s+", s.text):
                overlap = len(q & set(_W.findall(sent.lower())))
                if overlap:
                    scored.append((overlap, s.sid, sent.strip()))
        if not scored:
            return ABSTAIN_TOKEN
        scored.sort(key=lambda t: -t[0])
        parts, seen = [], set()
        for _, sid, sent in scored[:3]:
            if sent not in seen:
                seen.add(sent)
                parts.append(f"{sent.rstrip('.!?')} [{sid}].")
        return " ".join(parts)


def make_llm(settings) -> LLM:
    b = settings.llm_backend
    if b == "anthropic":
        return AnthropicLLM(settings.llm_model, settings.llm_max_tokens)
    if b == "hf":
        return HFLLM(settings.llm_model, settings.llm_max_tokens)
    return ExtractiveLLM()
