from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np


class VectorStore:
    """FAISS exact cosine search (inner product on L2-normalised vectors) + JSON metadata.

    IndexFlatIP is exact and fast up to ~1e5-1e6 chunks, which covers a typical compliance
    corpus. IndexIDMap2 lets us delete a document's chunks without rebuilding the index.
    """

    def __init__(self, dim: int, directory: Path):
        self.dim = dim
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        self.meta: dict[int, dict] = {}
        self.next_id = 0
        self._load()

    @property
    def _paths(self):
        return self.dir / "index.faiss", self.dir / "chunks.json"

    def _load(self):
        ipath, mpath = self._paths
        if ipath.exists() and mpath.exists():
            index = faiss.read_index(str(ipath))
            if index.d != self.dim:
                raise RuntimeError(
                    f"Index dim {index.d} != embedder dim {self.dim}; "
                    "the embedding model changed - delete the data dir and re-ingest."
                )
            self.index = index
            blob = json.loads(mpath.read_text())
            self.next_id = blob["next_id"]
            self.meta = {int(k): v for k, v in blob["meta"].items()}

    def save(self):
        ipath, mpath = self._paths
        faiss.write_index(self.index, str(ipath))
        mpath.write_text(json.dumps({"next_id": self.next_id, "meta": self.meta}))

    def add(self, chunks: list[dict], vectors: np.ndarray):
        if not chunks:
            return
        ids = np.arange(self.next_id, self.next_id + len(chunks), dtype="int64")
        self.index.add_with_ids(np.ascontiguousarray(vectors, dtype="float32"), ids)
        for i, c in zip(ids, chunks):
            self.meta[int(i)] = c
        self.next_id += len(chunks)
        self.save()

    def search(self, qvec: np.ndarray, k: int, doc_ids: list[str] | None = None) -> list[tuple[dict, float]]:
        total = self.index.ntotal
        if total == 0:
            return []
        n = total if doc_ids else min(k, total)  # flat index: filter by over-fetching everything
        scores, ids = self.index.search(np.ascontiguousarray(qvec.reshape(1, -1), dtype="float32"), n)
        out: list[tuple[dict, float]] = []
        for s, i in zip(scores[0], ids[0]):
            if i < 0:
                continue
            c = self.meta[int(i)]
            if doc_ids and c["doc_id"] not in doc_ids:
                continue
            out.append((c, float(s)))
            if len(out) == k:
                break
        return out

    def delete_doc(self, doc_id: str) -> int:
        ids = [i for i, c in self.meta.items() if c["doc_id"] == doc_id]
        if ids:
            self.index.remove_ids(np.array(ids, dtype="int64"))
            for i in ids:
                del self.meta[i]
            self.save()
        return len(ids)
