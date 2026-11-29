import json
import re
import threading
from dataclasses import asdict
from pathlib import Path

import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi

from app.config import EMBEDDING_MODEL, TOP_K
from app.ingest import Document, Sentence

BATCH_SIZE = 256
RRF_K = 60


def embed(texts: list[str]) -> np.ndarray:
    # text -> embedding via OpenAI API in batches, normalized to unit length
    client = OpenAI()
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts[start : start + BATCH_SIZE])
        vectors.extend(item.embedding for item in response.data)
    vectors = np.array(vectors, dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def rrf(scores: np.ndarray) -> np.ndarray:
    ranks = 1 + np.searchsorted(np.sort(-scores), -scores)
    return 1 / (RRF_K + ranks)


class Store:
    def __init__(self, data_dir: Path):
        self.index_path = data_dir / "index.json"
        self.embeddings_path = data_dir / "embeddings.npy"
        self.lock = threading.Lock()
        self.documents: list[Document] = []
        self.chunk_refs: list[tuple[int, int]] = []  # row i of the matrix belongs to (doc_id, chunk_id)
        self.embeddings = np.zeros((0, 0), dtype=np.float32)
        self.keyword_index = None
        # loads if model matches
        if self.index_path.exists() and self.embeddings_path.exists():
            index = json.loads(self.index_path.read_text(encoding="utf-8"))
            if index["embedding_model"] == EMBEDDING_MODEL:
                for doc in index["documents"]:
                    sentences = [Sentence(**s) for s in doc["sentences"]]
                    self.register(Document(doc["name"], sentences, doc["chunks"]))
                self.embeddings = np.load(self.embeddings_path)[: len(self.chunk_refs)]
                if self.chunk_refs:
                    self.index_keywords()

    def register(self, doc: Document) -> int:
        # 1. adds a document to a doc list
        # 2. links all its chunks to matrix rows
        doc_id = len(self.documents)
        self.documents.append(doc)
        self.chunk_refs.extend((doc_id, chunk_id) for chunk_id in range(len(doc.chunks)))
        return doc_id

    def index_keywords(self):
        self.keyword_index = BM25Okapi([tokenize(self.documents[d].chunk_text(c)) for d, c in self.chunk_refs])

    def add(self, doc: Document) -> int:
        # 1. embeds chunks
        # 2. appends rows to embedding matrix
        # 3. registers document, rebuilds the keyword index and saves index
        vectors = embed([doc.chunk_text(chunk_id) for chunk_id in range(len(doc.chunks))])
        with self.lock:
            self.embeddings = np.vstack([self.embeddings, vectors]) if len(self.embeddings) else vectors
            doc_id = self.register(doc)
            self.index_keywords()
            self.save()
        return doc_id

    def search(self, question: str, doc_ids: list[int] | None = None, k: int = TOP_K) -> list[tuple[int, int]]:
        # 1. keeping only selected documents
        # 2. computing similarity scores (embeddings) and keyword scores (BM25), fused by rank
        # 3. returning top-k best matches
        if not self.chunk_refs:
            return []
        query_vector = embed([question])[0]
        with self.lock:
            rows = [row for row, (doc_id, _) in enumerate(self.chunk_refs) if doc_ids is None or doc_id in doc_ids]
            if not rows:
                return []
            vector_scores = self.embeddings[rows] @ query_vector
            keyword_scores = self.keyword_index.get_scores(tokenize(question))[rows]
        fused = rrf(vector_scores) + rrf(keyword_scores)
        best = np.argsort(-fused)[:k]
        return [self.chunk_refs[rows[i]] for i in best]

    def save(self):
        # stores index and embeddings to disk
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.embeddings_path, self.embeddings)
        index = {"embedding_model": EMBEDDING_MODEL, "documents": [asdict(doc) for doc in self.documents]}
        self.index_path.write_text(json.dumps(index), encoding="utf-8")
