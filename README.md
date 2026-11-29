## 1. Doc query response with citations
 - Summary: upload PDF/DOCX files -> ask questions -> get answers + every claim cited in the document, page and exact sentence

## 2. Quick start
- **Requirements:**
  - Python 3.11+ and `uv`;
  - an OpenAI API key, or any OpenAI-compatible provider through `OPENAI_BASE_URL` (Gemini, Ollama…);
  - LibreOffice for DOCX files (`SOFFICE_PATH` if it isn't on PATH; the Windows default is detected).
- **Steps:**
  1. `uv sync`
  2. copy `.env.example` to `.env` and add the key
  3. `uv run uvicorn app.main:app`
  4. open http://127.0.0.1:8000
- **Tests:** `uv run pytest`, which needs no API key.
- **Evaluation:** `uv run python -m eval.run_eval`, with `--answers` to see the answers and `--judge` for the LLM judge.
- **Resetting the app:** delete `data/`.

## 3. The pipeline
1. **Upload:** DOCX converted to PDF with LibreOffice: only PDF has real pages
2. **Parsing:** PyMuPDF reads whole PDF -> removes repeated headers and footers -> pages joined into one string + remembering page cuts
3. **Chunking:** Chonkie's `SentenceChunker` makes ~200 words chunks from whole sentences. Each sentence gets the page where it starts.
4. **Indexing:** embeddings (`text-embedding-3-small`) are stored in a numpy matrix, with a BM25 keyword index next to it. Everything is saved in `data/`.
5. **Query:**
   - an LLM rewrites the message plus the recent chat into a search query
   - hybrid search (embeddings + BM25, merged with RRF) returns the top 8 chunks
   - their sentences are labelled S1…Sn
6. **Answer:** `gpt-5.4-mini` returns structured JSON (answer parts + supporting sentences IDs) -> Code copies the exact sentence text and page (model never writes a quote) -> Invalid IDs are dropped -> neighbouring sentences merge into one quote.
7. **UI:** one minimalist HTML page. Functionalities: choosing documents to search, chat memory lives in the browser, and "Searched for" shows the rewritten query.

## 4. Design decisions
- **Sentence-ID citations** -> the quote can't be invented or paraphrased, the page comes from metadata -> rejected: the LLM writing quotes or pages
- **DOCX -> PDF** -> DOCX has no pages (Word computes them) -> rejected: guessing pages from the XML
- **Chonkie sentence chunker** -> never cuts a sentence and gives offsets -> rejected: LangChain recursive splitting (cuts sentences), semantic chunking (slow and computationally expensive), a custom chunker (time constraints risks, unpredicted errors)
- **Own numpy index** -> exact and instant at this size, transparent -> rejected: Chroma/FAISS, pgvector or Qdrant would be the choice at scale.
- **Hybrid search** -> kept only after measuring: embeddings miss identifiers (report numbers) -> BM25 alone is worse on natural questions.
- **Query rewriting, always on** -> measured: follow-ups and long messages -> rejected: rewriting only when there's chat history.
- **No LangChain or LlamaIndex** -> a small pipeline that can be explained line by line.
- **Provider switch through `.env`** (`OPENAI_BASE_URL` + model names).

## 5. Evaluation
- **Set:** 23 questions on 4 public-domain US government documents (wildfires): single-source, multi-place, cross-document, exact-term, identifier, follow-up, long rambling messages, and 2 unanswerable. Set is written by AI with author verification, no held-out set, 2-3 runs per comparison; differences under ~0.05 are not significant.
- **Metrics** and OpenAI results:
  - retrieval (expected page among the retrieved chunks): 1.00
  - MRR (rank of the first relevant chunk): 0.94
  - citation recall and precision (page level): r = 1.00, p = 0.95–0.96
  - correct "not found" handling: 23/23
  - leaked IDs: 0
  - judge (gpt-5.5, 2 runs on the final code): s = 0.94–0.98, c = 0.85–0.89 - incomplete answers are mostly long lists, the judge also catches claims whose quote doesn't fully support them, which page-level precision can't see
- **Measured decisions**:
  - hybrid search: retrieval 0.93 → 1.00 (an identifier question was missed by vector search alone)
  - query rewriting: MRR 0.82 → 0.92, follow-ups 0.67 → 1.00
  - the "answer only what was asked" prompt rule: precision 0.977 → 0.997.

## 6. Limitations
- no OCR (scanned PDFs are rejected)
- tables come out as plain text rows
- footnotes can sit inside sentences that cross a page
- DOCX pages follow LibreOffice's layout, not Word's
- documents are sent to the API provider
- single user, no authentication, no document deletion (reset by deleting `data/`)
- PyMuPDF is AGPL