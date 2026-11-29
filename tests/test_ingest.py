from pathlib import Path

import pymupdf
import pytest

from app.config import SOFFICE_PATH
from app.ingest import load_document

DOCS = Path(__file__).parent.parent / "eval" / "docs"


def make_pdf(path: Path, pages: list[list[str]], line_gap: int = 20) -> Path:
    pdf = pymupdf.open()
    for lines in pages:
        page = pdf.new_page()
        for i, line in enumerate(lines):
            page.insert_text((72, 72 + line_gap * i), line)
    pdf.save(path)
    return path


def test_sentence_crossing_pages_gets_start_page(tmp_path):
    path = make_pdf(
        tmp_path / "sample.pdf",
        [
            ["Wildfires burned many acres last year.", "The largest fire started in the"],
            ["northern forest in early June.", "Crews contained it in August."],
        ],
    )
    pages = {s.text: s.page for s in load_document(path).sentences}
    assert pages["Wildfires burned many acres last year."] == 1
    assert pages["The largest fire started in the northern forest in early June."] == 1
    assert pages["Crews contained it in August."] == 2


def test_new_page_after_closing_bracket_and_blank_page(tmp_path):
    path = make_pdf(
        tmp_path / "boundaries.pdf",
        [["The season ended late (in November.)"], [], ["Next year looks drier."]],
    )
    pages = {s.text: s.page for s in load_document(path).sentences}
    assert pages["The season ended late (in November.)"] == 1
    assert pages["Next year looks drier."] == 3


def test_repeated_headers_and_footers_are_removed(tmp_path):
    bodies = [
        "Lightning starts most fires in Alaska.",
        "Drought makes forests easier to burn.",
        "Prescribed burns reduce hazardous fuels.",
        "Suppression costs rose over the decade.",
    ]
    path = make_pdf(
        tmp_path / "report.pdf",
        [["Annual Fire Report", body, f"Page {n}"] for n, body in enumerate(bodies, 1)],
        line_gap=300,
    )
    text = " ".join(s.text for s in load_document(path).sentences)
    assert "Annual Fire Report" not in text
    assert "Page" not in text
    assert all(body in text for body in bodies)


def test_number_only_rows_are_kept_while_page_numbers_repeat(tmp_path):
    pages = [
        ["Acres burned by year.", "2018 2019 2020 2021 2022", "1"],
        ["Lightning starts most fires.", "Drought makes forests easier to burn.", "2"],
        ["Crews build fire lines.", "Smoke can harm health.", "3"],
    ]
    path = make_pdf(tmp_path / "table.pdf", pages, line_gap=300)
    words = " ".join(s.text for s in load_document(path).sentences).split()
    assert "2018 2019 2020 2021 2022" in " ".join(words)
    assert not {"1", "2", "3"} & set(words)


def test_chunks_are_consecutive_sentences_covering_all():
    doc = load_document(DOCS / "crs-hazardous-fuels-wildfire-mitigation-2025.pdf")
    covered = set()
    for ids in doc.chunks:
        assert ids == list(range(ids[0], ids[-1] + 1))
        covered.update(ids)
    assert covered == set(range(len(doc.sentences)))


def test_pdf_without_text_is_rejected(tmp_path):
    path = make_pdf(tmp_path / "scan.pdf", [[]])
    with pytest.raises(ValueError):
        load_document(path)


@pytest.mark.skipif(not Path(SOFFICE_PATH).exists(), reason="LibreOffice not installed")
def test_docx_is_converted_with_pages():
    doc = load_document(DOCS / "crs-climate-change-wildfires-2023.docx")
    assert max(s.page for s in doc.sentences) > 1
