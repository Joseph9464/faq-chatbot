"""Text extraction, source locators, and durable document storage."""

import csv
import hashlib
import json
import re
import sqlite3
import unicodedata
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from io import BytesIO, StringIO
from pathlib import Path
from threading import RLock
from zlib import error as ZlibError

from pypdf import PdfReader
from pypdf.errors import PyPdfError

_MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".csv": "text/csv",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
}
_MAX_SOURCE_CHARACTERS = 2_000_000
_MAX_CHUNK_CHARACTERS = 6_000
_MAX_PAGES = 1_000
_MAX_CHUNKS = 12_000
_CONTROL_CHARACTERS = str.maketrans(
    "", "", "".join(map(chr, [*range(9), 11, 12, *range(14, 32), 127]))
)
_TOKEN = re.compile(r"\S{1,512}")


@dataclass(frozen=True, slots=True)
class Chunk:
    """A text span with a locator in its cleaned source document."""

    id: str
    document_id: str
    filename: str
    locator: dict[str, int | str]
    text: str
    fingerprint: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "fingerprint", hashlib.sha256(self.text.encode()).hexdigest())

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "document_id": self.document_id,
            "filename": self.filename,
            "locator": dict(self.locator),
            "text": self.text,
        }


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = text.translate(_CONTROL_CHARACTERS)
    return "\n".join(" ".join(line.split()) for line in text.split("\n"))


def _pdf_units(data: bytes) -> Iterator[tuple[str, dict]]:
    if not data.startswith(b"%PDF-"):
        raise ValueError("The file does not have a PDF header.")
    try:
        pdf = PdfReader(BytesIO(data), strict=False)
        if pdf.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported.")
        if len(pdf.pages) > _MAX_PAGES:
            raise ValueError(f"PDFs may contain at most {_MAX_PAGES:,} pages.")
        for page_number, page in enumerate(pdf.pages, start=1):
            yield page.extract_text() or "", {"type": "page", "page": page_number}
    except (PyPdfError, OSError, TypeError, RecursionError, NotImplementedError, ZlibError) as exc:
        raise ValueError("The PDF could not be read.") from exc


def _csv_units(text: str) -> Iterator[tuple[str, dict]]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    rows = csv.reader(StringIO(text, newline=""), strict=True)
    line_start = 1
    try:
        for row_number, row in enumerate(rows, start=1):
            line_end = rows.line_num
            if any(cell.strip() for cell in row):
                yield (
                    "\n".join(lines[line_start - 1 : line_end]),
                    {
                        "type": "row",
                        "row": row_number,
                        "start_line": line_start,
                        "end_line": line_end,
                    },
                )
            line_start = line_end + 1
    except csv.Error as exc:
        raise ValueError("The CSV contains a malformed or oversized field.") from exc


def _source_units(extension: str, data: bytes) -> Iterator[tuple[str, dict]]:
    if extension == ".pdf":
        yield from _pdf_units(data)
        return
    try:
        text = data.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError("Text, CSV, and Markdown uploads must use UTF-8 encoding.") from exc
    if "\x00" in text:
        raise ValueError("The text upload contains binary content.")
    if extension == ".csv":
        yield from _csv_units(text)
    else:
        yield text, {"type": "lines"}


def _spans(text: str, size: int, overlap: int) -> Iterator[tuple[int, int]]:
    tokens = [(match.start(), match.end()) for match in _TOKEN.finditer(text)]
    start = 0
    while start < len(tokens):
        char_start = tokens[start][0]
        stop = start + 1
        while (
            stop < min(len(tokens), start + size)
            and tokens[stop][1] - char_start <= _MAX_CHUNK_CHARACTERS
        ):
            stop += 1
        yield char_start, tokens[stop - 1][1]
        if stop == len(tokens):
            break
        actual_overlap = overlap if stop - start == size else min(overlap, (stop - start) // 2)
        start = stop - actual_overlap


def _extract_chunks(
    data: bytes, extension: str, document_id: str, filename: str, size: int, overlap: int
) -> list[Chunk]:
    chunks = []
    total_characters = 0
    for raw_text, locator in _source_units(extension, data):
        total_characters += len(raw_text)
        if total_characters > _MAX_SOURCE_CHARACTERS:
            raise ValueError(
                f"Extracted text exceeds the {_MAX_SOURCE_CHARACTERS:,}-character limit."
            )
        text = _clean(raw_text)
        line_breaks = (
            [match.start() for match in re.finditer("\n", text)]
            if locator["type"] == "lines"
            else []
        )
        for char_start, char_end in _spans(text, size, overlap):
            if len(chunks) >= _MAX_CHUNKS:
                raise ValueError(f"The document exceeds the {_MAX_CHUNKS:,}-chunk limit.")
            span_locator = {**locator, "char_start": char_start, "char_end": char_end}
            if locator["type"] == "lines":
                span_locator.update(
                    start=bisect_right(line_breaks, char_start) + 1,
                    end=bisect_right(line_breaks, char_end - 1) + 1,
                )
            chunk_id = hashlib.sha256(f"{document_id}:{len(chunks)}".encode()).hexdigest()
            chunks.append(
                Chunk(chunk_id, document_id, filename, span_locator, text[char_start:char_end])
            )
    if not chunks:
        raise ValueError(
            "No indexable text was extracted. Scanned PDFs require OCR before ingestion."
        )
    return chunks


class DocumentStore:
    """Persist document and chunk metadata atomically in workspace-scoped SQLite."""

    def __init__(
        self,
        path: str | Path,
        *,
        max_upload_bytes: int = 10 * 1024 * 1024,
        chunk_size: int = 220,
        chunk_overlap: int = 35,
    ) -> None:
        if max_upload_bytes < 1:
            raise ValueError("The upload limit must be positive.")
        if not 0 <= chunk_overlap < chunk_size <= 1024:
            raise ValueError("Chunking requires 0 <= overlap < size <= 1024.")
        self.max_upload_bytes = max_upload_bytes
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._db = sqlite3.connect(str(path), timeout=30, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                workspace TEXT NOT NULL,
                id TEXT NOT NULL,
                filename TEXT NOT NULL,
                media_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                checksum TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (workspace, id)
            );
            CREATE TABLE IF NOT EXISTS chunks (
                workspace TEXT NOT NULL,
                document_id TEXT NOT NULL,
                position INTEGER NOT NULL,
                id TEXT NOT NULL,
                locator TEXT NOT NULL,
                text TEXT NOT NULL,
                PRIMARY KEY (workspace, document_id, position),
                FOREIGN KEY (workspace, document_id) REFERENCES documents (workspace, id) ON DELETE CASCADE
            );
        """)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def ingest(self, workspace: str, filename: str, data: bytes) -> dict:
        filename = unicodedata.normalize("NFC", filename).strip()
        if (
            not filename
            or len(filename) > 255
            or any(
                character in "/\\" or unicodedata.category(character).startswith("C")
                for character in filename
            )
        ):
            raise ValueError("Provide a valid filename without a path.")
        extension = Path(filename).suffix.lower()
        if extension not in _MEDIA_TYPES:
            raise ValueError("Supported formats are PDF, TXT, CSV, and Markdown.")
        if not data or len(data) > self.max_upload_bytes:
            raise ValueError(f"Upload size must be between 1 and {self.max_upload_bytes:,} bytes.")
        checksum = hashlib.sha256(data).hexdigest()
        document_id = hashlib.sha256(f"{workspace}\0{filename}\0{checksum}".encode()).hexdigest()
        with self._lock:
            existing = self._document(workspace, document_id)
        if existing is not None:
            return existing

        chunks = _extract_chunks(
            data, extension, document_id, filename, self.chunk_size, self.chunk_overlap
        )
        created_at = datetime.now(UTC).isoformat(timespec="seconds")
        with self._lock, self._db:
            inserted = self._db.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (workspace, id) DO NOTHING",
                (
                    workspace,
                    document_id,
                    filename,
                    _MEDIA_TYPES[extension],
                    len(data),
                    checksum,
                    len(chunks),
                    created_at,
                ),
            )
            if inserted.rowcount:
                self._db.executemany(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        (
                            workspace,
                            document_id,
                            index,
                            chunk.id,
                            json.dumps(chunk.locator),
                            chunk.text,
                        )
                        for index, chunk in enumerate(chunks)
                    ),
                )
            return self._document(workspace, document_id)

    def _document(self, workspace: str, document_id: str) -> dict | None:
        row = self._db.execute(
            "SELECT id, filename, media_type, size_bytes, checksum, chunk_count, created_at "
            "FROM documents WHERE workspace = ? AND id = ?",
            (workspace, document_id),
        ).fetchone()
        return dict(row) if row is not None else None

    def documents(self, workspace: str) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, filename, media_type, size_bytes, checksum, chunk_count, created_at "
                "FROM documents WHERE workspace = ? ORDER BY created_at DESC, id",
                (workspace,),
            ).fetchall()
        return [dict(row) for row in rows]

    def chunks(self, workspace: str, *, document_id: str | None = None) -> list[Chunk]:
        query = (
            "SELECT chunks.id, chunks.document_id, documents.filename, chunks.locator, chunks.text "
            "FROM chunks JOIN documents ON chunks.workspace = documents.workspace AND chunks.document_id = documents.id "
            "WHERE chunks.workspace = ?"
        )
        parameters = (workspace,)
        if document_id is not None:
            query += " AND chunks.document_id = ?"
            parameters += (document_id,)
        query += " ORDER BY chunks.document_id, chunks.position"
        with self._lock:
            rows = self._db.execute(query, parameters).fetchall()
        return [Chunk(row[0], row[1], row[2], json.loads(row[3]), row[4]) for row in rows]
