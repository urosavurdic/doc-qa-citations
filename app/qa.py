from openai import OpenAI
from pydantic import BaseModel

from app.config import CHAT_MODEL
from app.prompts import ANSWER_PROMPT
from app.store import Store


class AnswerPart(BaseModel):
    text: str
    sentence_ids: list[str]


class Answer(BaseModel):
    found_in_documents: bool
    parts: list[AnswerPart]


def ask(store: Store, question: str, doc_ids: list[int] | None = None) -> dict:
    # retrieves sentences, forms the question prompt and returns the cited answer
    hits = store.search(question, doc_ids)
    if not hits:
        return {"found_in_documents": False, "parts": [], "citations": []}
    context, labels = build_context(store, hits)
    response = OpenAI().chat.completions.parse(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": ANSWER_PROMPT},
            {"role": "user", "content": f"Sentences:\n{context}\n\nQuestion: {question}"},
        ],
        response_format=Answer,
    )
    parsed = response.choices[0].message.parsed
    if parsed is None:
        return {"found_in_documents": False, "parts": [], "citations": []}
    return build_answer(store, parsed, labels)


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
