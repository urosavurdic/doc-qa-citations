from app.ingest import Document, Sentence
from app.qa import Answer, AnswerPart, build_answer, build_context, format_history
from app.store import Store


def make_store(tmp_path) -> Store:
    store = Store(tmp_path)
    store.register(
        Document(
            "a.pdf",
            [
                Sentence("Fires burned 7.6 million acres.", 1),
                Sentence("Most were in Alaska.", 1),
                Sentence("Costs rose.", 2),
                Sentence("Crews grew.", 3),
            ],
            [[0, 1, 2], [2, 3]],
        )
    )
    store.register(Document("b.pdf", [Sentence("Climate change lengthens fire seasons.", 4)], [[0]]))
    return store


def test_context_labels_each_sentence_once_across_overlapping_chunks(tmp_path):
    context, labels = build_context(make_store(tmp_path), [(0, 0), (0, 1), (1, 0)])
    assert labels == {"S1": (0, 0), "S2": (0, 1), "S3": (0, 2), "S4": (0, 3), "S5": (1, 0)}
    assert context.count("Costs rose.") == 1
    assert "[Document: b.pdf]\nS5: Climate change lengthens fire seasons." in context


def test_answer_maps_ids_merges_neighbours_and_drops_invalid(tmp_path):
    store = make_store(tmp_path)
    _, labels = build_context(store, [(0, 0), (0, 1), (1, 0)])
    parsed = Answer(
        found_in_documents=True,
        parts=[
            AnswerPart(text="7.6 million acres burned, mostly in Alaska.", sentence_ids=["s2", "[S1]", "S99"]),
            AnswerPart(text="Fire seasons are longer.", sentence_ids=["S5"]),
            AnswerPart(text="Costs and crews grew.", sentence_ids=["S3", "S4"]),
            AnswerPart(text="Mostly Alaska.", sentence_ids=["S1", "S2"]),
        ],
    )
    result = build_answer(store, parsed, labels)
    assert result["found_in_documents"]
    assert result["citations"] == [
        {"id": 1, "document": "a.pdf", "page": 1, "quote": "Fires burned 7.6 million acres. Most were in Alaska."},
        {"id": 2, "document": "b.pdf", "page": 4, "quote": "Climate change lengthens fire seasons."},
        {"id": 3, "document": "a.pdf", "page": 2, "quote": "Costs rose. Crews grew."},
    ]
    assert [part["citations"] for part in result["parts"]] == [[1], [2], [3], [1]]


def test_not_found_answer_has_no_citations(tmp_path):
    store = make_store(tmp_path)
    _, labels = build_context(store, [(0, 0)])
    parsed = Answer(found_in_documents=False, parts=[AnswerPart(text="Not in the documents.", sentence_ids=["S1"])])
    result = build_answer(store, parsed, labels)
    assert result == {
        "found_in_documents": False,
        "parts": [{"text": "Not in the documents.", "citations": []}],
        "citations": [],
    }


def test_answer_without_valid_citations_is_not_found(tmp_path):
    store = make_store(tmp_path)
    _, labels = build_context(store, [(0, 0)])
    parsed = Answer(found_in_documents=True, parts=[AnswerPart(text="A guess.", sentence_ids=["S42"])])
    result = build_answer(store, parsed, labels)
    assert not result["found_in_documents"]
    assert result["citations"] == []


def test_history_is_formatted_for_the_prompts():
    assert format_history([]) == ""
    turn = {"question": "How many acres burned?", "answer": "7.6 million acres."}
    assert format_history([turn]) == "Conversation so far:\nUser: How many acres burned?\nAssistant: 7.6 million acres.\n\n"
