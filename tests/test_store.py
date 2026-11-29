import numpy as np

from app import store
from app.ingest import Document, Sentence
from app.store import Store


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
    assert reloaded.search("zebra crossing", k=1) == [(1, 0)]


def test_hybrid_search_lifts_exact_keyword_matches(tmp_path, monkeypatch):
    vectors = {"lodge fire history": [1, 0], "dragon bravo fire": [0.8, 0.6], "bravo team": [0, 1], "dragon bravo": [1, 0]}
    monkeypatch.setattr(store, "embed", lambda texts: np.array([vectors[t] for t in texts], dtype=np.float32))
    index = Store(tmp_path)
    index.add(make_doc("a.pdf", ["lodge fire history", "dragon bravo fire", "bravo team"]))
    assert index.search("dragon bravo", k=1) == [(0, 1)]


def test_question_without_keyword_matches_falls_back_to_vector_ranking(tmp_path):
    index = Store(tmp_path)
    index.add(make_doc("a.pdf", ["fire", "water", "zebra zone"]))
    assert index.search("zzz", k=1) == [(0, 2)]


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
