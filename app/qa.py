from openai import OpenAI
from pydantic import BaseModel

from app.config import CHAT_MODEL, MAX_HISTORY_TURNS
from app.prompts import ANSWER_PROMPT, REWRITE_PROMPT
from app.store import Store


class AnswerPart(BaseModel):
    text: str
    sentence_ids: list[str]


class Answer(BaseModel):
    found_in_documents: bool
    parts: list[AnswerPart]


def ask(store: Store, question: str, doc_ids: list[int] | None = None, history: list[dict] | None = None) -> dict:
    # rewrites the question into a search query, retrieves sentences, forms the question prompt and returns the cited answer
    history = (history or [])[-MAX_HISTORY_TURNS:]
    query = rewrite_query(question, history)
    hits = store.search(query, doc_ids)
    result = {"found_in_documents": False, "parts": [], "citations": []}
    if hits:
        context, labels = build_context(store, hits)
        response = OpenAI().chat.completions.parse(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": ANSWER_PROMPT},
                {"role": "user", "content": f"{format_history(history)}Sentences:\n{context}\n\nQuestion: {question}"},
            ],
            response_format=Answer,
        )
        parsed = response.choices[0].message.parsed
        if parsed is not None:
            result = build_answer(store, parsed, labels)
    result["search_query"] = query
    return result


def format_history(history: list[dict]) -> str:
    if not history:
        return ""
    turns = "\n".join(f"User: {turn['question']}\nAssistant: {turn['answer']}" for turn in history)
    return f"Conversation so far:\n{turns}\n\n"


def rewrite_query(question: str, history: list[dict]) -> str:
    response = OpenAI().chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": REWRITE_PROMPT},
            {"role": "user", "content": f"{format_history(history)}Latest message: {question}"},
        ],
    )
    return (response.choices[0].message.content or "").strip() or question


def build_context(store: Store, hits: list[tuple[int, int]]) -> tuple[str, dict[str, tuple[int, int]]]:
    # maps sentence IDs (S1, S2...) and resolves repetition across overlapping chunks
    labels = {}
    blocks = []
    for doc_id, chunk_id in hits:
        doc = store.documents[doc_id]
        lines = []
        for sentence_id in doc.chunks[chunk_id]:
            if (doc_id, sentence_id) in labels.values():
                continue
            label = f"S{len(labels) + 1}"
            labels[label] = (doc_id, sentence_id)
            lines.append(f"{label}: {doc.sentences[sentence_id].text}")
        if lines:
            blocks.append("\n".join([f"[Document: {doc.name}]", *lines]))
    return "\n\n".join(blocks), labels


def build_answer(store: Store, parsed: Answer, labels: dict[str, tuple[int, int]]) -> dict:
    # resolves sentence ID inconsistencies, merges neighbouring sentences and numbers the citations
    if not parsed.found_in_documents:
        return {
            "found_in_documents": False,
            "parts": [{"text": part.text, "citations": []} for part in parsed.parts],
            "citations": [],
        }
    numbers = {}
    citations = []
    parts = []
    for part in parsed.parts:
        refs = set()
        for label in part.sentence_ids:
            label = label.strip(" []()").upper()
            if label in labels:
                refs.add(labels[label])
        part_numbers = []
        for group in merge_adjacent(sorted(refs)):
            key = tuple(group)
            if key not in numbers:
                numbers[key] = len(numbers) + 1
                doc_id, first = group[0]
                doc = store.documents[doc_id]
                citations.append(
                    {
                        "id": numbers[key],
                        "document": doc.name,
                        "page": doc.sentences[first].page,
                        "quote": " ".join(doc.sentences[i].text for _, i in group),
                    }
                )
            part_numbers.append(numbers[key])
        parts.append({"text": part.text, "citations": part_numbers})
    return {"found_in_documents": bool(citations), "parts": parts, "citations": citations}


def merge_adjacent(refs: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    # merges consecutive sentences
    groups = []
    for doc_id, sentence_id in refs:
        if groups and groups[-1][-1] == (doc_id, sentence_id - 1):
            groups[-1].append((doc_id, sentence_id))
        else:
            groups.append([(doc_id, sentence_id)])
    return groups
