import numpy as np
import pytest

from app import store


def fake_embed(texts: list[str]) -> np.ndarray:
    letters = "abcdefghijklmnopqrstuvwxyz"
    vectors = np.array([[text.count(c) for c in letters] for text in texts], dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture(autouse=True)
def no_api(monkeypatch):
    monkeypatch.setattr(store, "embed", fake_embed)
