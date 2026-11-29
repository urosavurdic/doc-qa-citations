import numpy as np
import pytest

from app import store
from app.ingest import Document, Sentence
from app.store import Store


def fake_embed(texts: list[str]) -> np.ndarray:
    letters = "abcdefghijklmnopqrstuvwxyz"
    vectors = np.array([[text.count(c) for c in letters] for text in texts], dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture(autouse=True)
def no_api(monkeypatch):
    monkeypatch.setattr(store, "embed", fake_embed)


def make_doc(name: str, texts: list[str]) -> Document:
    return Document(name, [Sentence(text, page=1) for text in texts], [[i] for i in range(len(texts))])


def test_documents_persist_and_reload(tmp_path):
    first = Store(tmp_path)
    first.add(make_doc("a.pdf", ["fire season", "water levels"]))
    first.add(make_doc("b.pdf", ["zebra crossing"]))
    reloaded = Store(tmp_path)
    assert [doc.name for doc in reloaded.documents] == ["a.pdf", "b.pdf"]
    assert reloaded.chunk_refs == [(0, 0), (0, 1), (1, 0)]
    assert np.allclose(reloaded.embeddings, first.embeddings)


def test_search_ranks_by_similarity_and_filters_documents(tmp_path):
    index = Store(tmp_path)
    index.add(make_doc("a.pdf", ["fire season", "water levels"]))
    index.add(make_doc("b.pdf", ["fire"]))
    assert index.search("fire", k=2) == [(1, 0), (0, 0)]
    assert index.search("fire", doc_ids=[1], k=3) == [(1, 0)]


def test_changed_embedding_model_starts_empty(tmp_path, monkeypatch):
    Store(tmp_path).add(make_doc("a.pdf", ["fire season"]))
    monkeypatch.setattr(store, "EMBEDDING_MODEL", "other-model")
    fresh = Store(tmp_path)
    assert fresh.documents == []
    assert fresh.chunk_refs == []
    assert len(fresh.embeddings) == 0
