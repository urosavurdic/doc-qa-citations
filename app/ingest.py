# document processing and chunking

import bisect
import re
import subprocess
import tempfile
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from chonkie import SentenceChunker
from chonkie.chunker.base import split_text_by_delimiters

from app.config import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS, SOFFICE_PATH

BLOCK_FLAGS = pymupdf.TEXTFLAGS_BLOCKS | pymupdf.TEXT_DEHYPHENATE
SOFFICE_PROFILE = Path(tempfile.gettempdir()) / "doc-qa-citations-soffice"
SOFFICE_LOCK = threading.Lock()

chunker = SentenceChunker(
    tokenizer="word",
    chunk_size=CHUNK_SIZE_WORDS,
    chunk_overlap=CHUNK_OVERLAP_WORDS,
)


@dataclass
class Sentence:
    text: str
    page: int


@dataclass
class Document:
    name: str
    sentences: list[Sentence]
    chunks: list[list[int]]

    def chunk_text(self, chunk_id: int) -> str:
        # rebuilds sentences -> text
        return " ".join(self.sentences[i].text for i in self.chunks[chunk_id])


def load_document(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pages = read_pages(path)
    elif suffix == ".docx":
        with tempfile.TemporaryDirectory() as tmp:
            pages = read_pages(docx_to_pdf(path, Path(tmp)))
    else:
        raise ValueError("unsupported file type (use PDF or DOCX)")

    text, page_starts = join_pages(pages)
    if not text.strip():
        raise ValueError("no extractable text (scanned PDF?)")

    sentences, sentence_starts = split_sentences(text, page_starts)
    chunks = []
    for chunk in chunker.chunk(text):
        ids = [
            i
            for i, start in enumerate(sentence_starts)
            if chunk.start_index <= start < chunk.end_index
        ]
        chunks.append(ids)
    return Document(name=path.name, sentences=sentences, chunks=chunks)


def read_pages(pdf_path: Path) -> list[str]:
    try:
        pdf = pymupdf.open(pdf_path)
    except RuntimeError as error:
        raise ValueError("cannot be opened as a PDF") from error
    with pdf:
        pages = [
            [" ".join(block[4].split()) for block in page.get_text("blocks", sort=True, flags=BLOCK_FLAGS)]
            for page in pdf
        ]
    repeated = repeated_blocks(pages)
    return [
        "\n".join(block for block in blocks if block and block_key(block) not in repeated)
        for blocks in pages
    ]


def block_key(block: str) -> str:
    return re.sub(r"\d+", "", block).strip() or re.sub(r"\d+", "#", block)


def repeated_blocks(pages: list[list[str]]) -> set[str]:
    if len(pages) < 3:
        return set()
    counts = Counter(key for blocks in pages for key in {block_key(b) for b in blocks})
    return {key for key, count in counts.items() if count > len(pages) / 2}


def join_pages(pages: list[str]) -> tuple[str, list[int]]:
    text = ""
    page_starts = []
    for page in pages:
        if text and page:
            text += " " if page[0].islower() else "\n"
        page_starts.append(len(text))
        text += page
    return text, page_starts


def split_sentences(text: str, page_starts: list[int]) -> tuple[list[Sentence], list[int]]:
    sentences = []
    starts = []
    position = 0
    pieces = split_text_by_delimiters(
        text,
        delimiters=chunker.delim,
        include_delim=chunker.include_delim,
        min_chars=chunker.min_characters_per_sentence,
    )
    for piece in pieces:
        sentence = " ".join(piece.split())
        if sentence:
            sentences.append(Sentence(text=sentence, page=bisect.bisect_right(page_starts, position)))
            starts.append(position)
        position += len(piece)
    return sentences, starts


def docx_to_pdf(docx_path: Path, out_dir: Path) -> Path:
    # docx -> pdf via LibreOffice: pdf stores page numbers
    command = [
        SOFFICE_PATH,
        f"-env:UserInstallation={SOFFICE_PROFILE.as_uri()}",
        "--headless",
        "--convert-to",
        "pdf",
        "--outdir",
        str(out_dir),
        str(docx_path),
    ]
    try:
        with SOFFICE_LOCK:
            subprocess.run(command, check=True, capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError("LibreOffice could not convert it (check SOFFICE_PATH)") from error
    pdf_path = out_dir / f"{docx_path.stem}.pdf"
    if not pdf_path.exists():
        raise RuntimeError("LibreOffice could not convert it")
    return pdf_path
