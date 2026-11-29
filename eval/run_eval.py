import json
import re
import shutil
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel

from app.config import JUDGE_MODEL
from app.ingest import load_document
from app.prompts import JUDGE_PROMPT
from app.qa import ask
from app.store import Store

EVAL_DIR = Path(__file__).parent
DATA_DIR = EVAL_DIR.parent / "data" / "eval"
ROW = "{:>2}  {:8}  {:>9}  {:>4}  {:>6}  {:>9}  {:>8}  {:>4}  {:>4}"
METRICS = ("retrieval", "mrr", "recall", "precision")
GRADES = {"yes": 1.0, "partial": 0.5, "no": 0.0}
Grade = Literal["yes", "partial", "no"]


class Verdict(BaseModel):
    support: list[Grade]
    completeness: Grade
    reason: str


def build_store() -> Store:
    docs = [load_document(path) for path in sorted((EVAL_DIR / "docs").iterdir()) if path.suffix in (".pdf", ".docx")]
    store = Store(DATA_DIR)
    if store.documents != docs:
        shutil.rmtree(DATA_DIR, ignore_errors=True)
        store = Store(DATA_DIR)
        for doc in docs:
            store.add(doc)
    return store


def retrieved_chunks(store: Store, query: str) -> list[set[tuple[str, int]]]:
    # returns ALL the pages of each chunk that search found, best match first
    chunks = []
    for doc_id, chunk_id in store.search(query):
        doc = store.documents[doc_id]
        chunks.append({(doc.name, doc.sentences[i].page) for i in doc.chunks[chunk_id]})
    return chunks


def evaluate(store: Store, item: dict) -> dict:
    # calculates metrics for a single question
    start = time.perf_counter()
    result = ask(store, item["question"], history=item.get("history"))
    seconds = time.perf_counter() - start
    cited = {(c["document"], c["page"]) for c in result["citations"]}
    text = " ".join(part["text"] for part in result["parts"])
    scores = {
        "found_correct": result["found_in_documents"] == bool(item["sources"]),
        "leaked_ids": bool(re.search(r"\bS\d+\b", text)),
        "seconds": seconds,
        "result": result,
    }
    if item["sources"]:
        accepted = [{(s["document"], page) for page in s["pages"]} for s in item["sources"]]
        expected = set().union(*accepted)
        chunks = retrieved_chunks(store, result["search_query"])
        retrieved = set().union(*chunks)
        hits = [rank for rank, pages in enumerate(chunks, 1) if pages & expected]
        scores["retrieval"] = mean(bool(a & retrieved) for a in accepted)
        scores["mrr"] = 1 / hits[0] if hits else 0.0
        scores["recall"] = mean(bool(a & cited) for a in accepted)
        scores["precision"] = mean(c in expected for c in cited) if cited else 0.0
    return scores


def judge(item: dict, result: dict) -> dict:
    quotes = {c["id"]: f"[{c['document']} p.{c['page']}] {c['quote']}" for c in result["citations"]}
    lines = []
    for n, part in enumerate(result["parts"], 1):
        cited = " | ".join(quotes[i] for i in part["citations"]) or "none"
        lines.append(f"{n}. {part['text']}\n   Quotes: {cited}")
    parts = "\n".join(lines) or "none"
    response = OpenAI().chat.completions.parse(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {
                "role": "user",
                "content": f"Question: {item['question']}\nExpected answer: {item['expected_answer']}\n\nAnswer parts:\n{parts}",
            },
        ],
        response_format=Verdict,
    )
    verdict = response.choices[0].message.parsed
    if verdict is None:
        return {"support": None, "completeness": None, "reason": "the judge refused"}
    grades = [GRADES[grade] for grade in verdict.support]
    return {
        "support": mean(grades) if grades and len(grades) == len(result["parts"]) else None,
        "completeness": GRADES[verdict.completeness],
        "reason": verdict.reason,
    }


def average(values: list) -> str:
    values = [v for v in values if v is not None]
    return f"{mean(values):.2f}" if values else "-"


def main():
    # runs the evaluation on the questions in questions.json and prints a summary of the results
    store = build_store()
    questions = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
    rows = [evaluate(store, item) for item in questions]

    print(ROW.format("#", "type", *METRICS, "found ok", "leak", "sec"))
    for n, (item, row) in enumerate(zip(questions, rows), 1):
        metrics = [f"{row[k]:.2f}" if item["sources"] else "-" for k in METRICS]
        leak = "yes" if row["leaked_ids"] else "no"
        print(ROW.format(n, item["type"], *metrics, str(row["found_correct"]), leak, f"{row['seconds']:.1f}"))

    answerable = [row for item, row in zip(questions, rows) if item["sources"]]
    print("\nAverages over answerable questions:")
    for key in METRICS:
        print(f"  {key:10} {mean(row[key] for row in answerable):.2f}")
    print(f"  found ok   {sum(row['found_correct'] for row in rows)}/{len(rows)}")
    print(f"  leaked IDs {sum(row['leaked_ids'] for row in rows)}/{len(rows)}")

    if "--answers" in sys.argv:
        for n, (item, row) in enumerate(zip(questions, rows), 1):
            print(f"\n{n}. {item['question']}\n   searched: {row['result']['search_query']}")
            print(f"   expected: {item['expected_answer']}")
            for part in row["result"]["parts"]:
                print(f"   - {part['text']} {part['citations']}")
            for c in row["result"]["citations"]:
                print(f"     [{c['id']}] {c['document']} p.{c['page']}: {c['quote'][:120]}")

    if "--judge" in sys.argv:
        verdicts = [judge(item, row["result"]) for item, row in zip(questions, rows)]
        print(f"\nJudge ({JUDGE_MODEL}):")
        print(f"{'#':>2}  {'support':>7}  {'complete':>8}  reason")
        for n, verdict in enumerate(verdicts, 1):
            support, complete = average([verdict["support"]]), average([verdict["completeness"]])
            print(f"{n:>2}  {support:>7}  {complete:>8}  {verdict['reason']}")
        print(f"  support      {average([v['support'] for v in verdicts])}")
        print(f"  completeness {average([v['completeness'] for v in verdicts])}")


if __name__ == "__main__":
    main()
