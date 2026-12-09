from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src.documents import DocumentStore


def _pdf(*page_texts: str) -> bytes:
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=320, height=245)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 14 Tf 40 170 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_text_chunk_overlap_locators_and_durable_idempotency(tmp_path):
    path = tmp_path / "documents.sqlite"
    data = b"first  word second\r\nthird fourth\r\n\r\nfifth sixth"
    store = DocumentStore(path, chunk_size=4, chunk_overlap=1)
    initial = store.ingest("team-a", "guide.TXT", data)
    assert store.ingest("team-a", "guide.TXT", data) == initial
    assert initial["chunk_count"] == 2
    assert initial["size_bytes"] == len(data)
    assert initial["media_type"] == "text/plain"
    store.close()

    reopened = DocumentStore(path)
    assert reopened.documents("team-a") == [initial]
    chunks = reopened.chunks("team-a")
    cleaned = "first word second\nthird fourth\n\nfifth sixth"
    assert [chunk.text for chunk in chunks] == [
        "first word second\nthird",
        "third fourth\n\nfifth sixth",
    ]
    assert [(chunk.locator["start"], chunk.locator["end"]) for chunk in chunks] == [(1, 2), (2, 4)]
    for chunk in chunks:
        assert cleaned[chunk.locator["char_start"] : chunk.locator["char_end"]] == chunk.text
    assert reopened.documents("team-b") == []
    assert reopened.chunks("team-b") == []
    other = reopened.ingest("team-b", "guide.TXT", data)
    assert other["id"] != initial["id"]
    assert reopened.chunks("team-a", document_id=initial["id"]) == chunks
    assert reopened.chunks("team-a", document_id=other["id"]) == []
    reopened.close()


def test_pdf_page_csv_record_and_markdown_locators():
    store = DocumentStore(":memory:")
    pdf = store.ingest("ops", "report.pdf", _pdf("First page", "Second page"))
    csv = store.ingest("ops", "orders.csv", b'product,note\nmonitor,"under\nwarranty"\n')
    markdown = store.ingest("ops", "guide.md", b"# Title\n\nKeep this heading.")
    chunks = store.chunks("ops")
    pdf_chunks = [chunk for chunk in chunks if chunk.document_id == pdf["id"]]
    assert [(chunk.locator["page"], chunk.text) for chunk in pdf_chunks] == [
        (1, "First page"),
        (2, "Second page"),
    ]
    csv_row = next(
        chunk for chunk in chunks if chunk.document_id == csv["id"] and chunk.locator["row"] == 2
    )
    assert csv_row.text == 'monitor,"under\nwarranty"'
    assert csv_row.locator == {
        "type": "row",
        "row": 2,
        "start_line": 2,
        "end_line": 3,
        "char_start": 0,
        "char_end": len(csv_row.text),
    }
    md_chunk = next(chunk for chunk in chunks if chunk.document_id == markdown["id"])
    assert md_chunk.text == "# Title\n\nKeep this heading."
    assert md_chunk.locator["end"] == 3
    store.close()


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("../outside.txt", b"outside", "valid filename"),
        ("archive.zip", b"binary", "Supported formats"),
        ("binary.txt", b"invalid\x00", "binary content"),
        ("legacy.txt", b"invalid\xff", "UTF-8"),
        ("broken.csv", b'title,description\n1,"unterminated', "malformed"),
        ("broken.pdf", b"text file", "PDF header"),
        ("blank.md", b" \n\t", "No indexable text"),
        ("large.txt", b"x" * 101, "Upload size"),
    ],
)
def test_invalid_uploads_do_not_leave_partial_documents(name, content, message):
    store = DocumentStore(":memory:", max_upload_bytes=100)
    with pytest.raises(ValueError, match=message):
        store.ingest("ops", name, content)
    assert store.documents("ops") == []
    assert store.chunks("ops") == []
    store.close()


def test_concurrent_retries_keep_one_complete_document(tmp_path):
    path = tmp_path / "concurrent.sqlite"
    stores = [DocumentStore(path, chunk_size=3, chunk_overlap=0) for _ in range(2)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(
                stores[index % 2].ingest, "ops", "guide.txt", b"one two three four five six"
            )
            for index in range(16)
        ]
    results = [future.result() for future in futures]
    assert all(result == results[0] for result in results)
    assert stores[0].documents("ops") == [results[0]]
    assert len(stores[1].chunks("ops")) == 2
    for store in stores:
        store.close()
