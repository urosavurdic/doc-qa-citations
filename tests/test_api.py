import pymupdf
import pytest
from fastapi.testclient import TestClient
from openai import OpenAIError

from app import main
from app.store import Store


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "store", Store(tmp_path))
    return TestClient(main.app)


def pdf_bytes(text: str) -> bytes:
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), text)
    return pdf.tobytes()


def test_page_and_ask_return_results(client, monkeypatch):
    assert "Document Q&amp;A" in client.get("/").text
    answer = {"found_in_documents": False, "parts": [], "citations": []}
    sent = [{"question": "How many acres burned?", "answer": "7.6 million acres."}]

    def fake_ask(store, question, doc_ids, history):
        assert history == sent
        return answer

    monkeypatch.setattr(main, "ask", fake_ask)
    assert client.post("/ask", json={"question": "And then?", "history": sent}).json() == answer


def test_upload_lists_documents_and_reports_bad_files(client):
    files = [
        ("files", ("fires.pdf", pdf_bytes("Wildfires burned many acres last year."), "application/pdf")),
        ("files", ("notes.txt", b"plain text", "text/plain")),
        ("files", ("broken.pdf", b"not a pdf", "application/pdf")),
    ]
    body = client.post("/documents", files=files).json()
    assert body["documents"] == [{"id": 0, "name": "fires.pdf", "pages": 1}]
    assert body["errors"] == [
        "notes.txt: unsupported file type (use PDF or DOCX)",
        "broken.pdf: cannot be opened as a PDF",
    ]
    again = client.post("/documents", files=files[:1]).json()
    assert again["errors"] == ["fires.pdf: already uploaded"]


def test_ask_rejects_empty_question_and_reports_model_errors(client, monkeypatch):
    assert client.post("/ask", json={"question": "  "}).status_code == 400

    def failing_ask(*args):
        raise OpenAIError("model unavailable")

    monkeypatch.setattr(main, "ask", failing_ask)
    assert client.post("/ask", json={"question": "How many acres burned?"}).status_code == 502
