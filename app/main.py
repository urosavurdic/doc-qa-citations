import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from openai import OpenAIError
from pydantic import BaseModel

from app.config import DATA_DIR
from app.ingest import load_document
from app.qa import ask
from app.store import Store

INDEX_PAGE = Path(__file__).parent.parent / "static" / "index.html"

app = FastAPI(title="Document Q&A")
store = Store(DATA_DIR)


class Turn(BaseModel):
    question: str
    answer: str


class Question(BaseModel):
    question: str
    document_ids: list[int] | None = None
    history: list[Turn] = []


@app.get("/")
def index():
    return FileResponse(INDEX_PAGE)


@app.get("/documents")
def list_documents():
    return [
        {"id": doc_id, "name": doc.name, "pages": doc.sentences[-1].page}
        for doc_id, doc in enumerate(store.documents)
    ]


@app.post("/documents")
def upload_documents(files: list[UploadFile]):
    errors = []
    for file in files:
        name = Path(file.filename or "upload").name
        if any(doc.name == name for doc in store.documents):
            errors.append(f"{name}: already uploaded")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            try:
                path.write_bytes(file.file.read())
                store.add(load_document(path))
            except (OSError, ValueError, RuntimeError, OpenAIError) as error:
                errors.append(f"{name}: {error}")
    return {"documents": list_documents(), "errors": errors}


@app.post("/ask")
def ask_question(body: Question):
    if not body.question.strip():
        raise HTTPException(400, "The question is empty.")
    try:
        return ask(store, body.question, body.document_ids, [turn.model_dump() for turn in body.history])
    except OpenAIError as error:
        raise HTTPException(502, f"The language model request failed: {error}")
