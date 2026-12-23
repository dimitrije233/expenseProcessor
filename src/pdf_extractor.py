"""Text extraction with PyMuPDF."""
import hashlib
from dataclasses import dataclass
from pathlib import Path

import pymupdf

MIN_TEXT_CHARS = 20
MAX_TEXT_CHARS = 30_000


class DocumentError(Exception):
    """The document cannot be used; the message is shown to the reviewer."""


@dataclass
class Document:
    path: Path
    file_hash: str
    text: str = ""
    error: str = ""


def load_document(documents_dir: Path, name: str) -> Document:
    """Return the document's hash and text. Problems are reported in `error`."""
    base = documents_dir.resolve()
    name = name.strip().replace("\\", "/")
    if name.startswith(f"{base.name}/"):
        name = name[len(base.name) + 1:]
    if not name:
        raise DocumentError("No document is referenced; obtain the invoice or receipt.")
    if not Path(name).suffix:
        name += ".pdf"
    path = (base / name).resolve()
    if not path.is_relative_to(base):
        raise DocumentError(f"Document path '{name}' is outside the documents folder; verify it.")
    if not path.is_file():
        raise DocumentError(f"Document '{name}' was not found; obtain the file.")

    try:
        data = path.read_bytes()
    except OSError:
        raise DocumentError(f"Document '{name}' could not be opened; check the file.") from None
    # Hash first, so unreadable duplicates are still detected.
    document = Document(path, hashlib.sha256(data).hexdigest())
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                document.error = f"'{name}' is password protected; obtain an unlocked copy."
                return document
            document.text = "\n".join(page.get_text(sort=True) for page in pdf).strip()
    except Exception:  # PyMuPDF raises several types for damaged files
        document.error = f"'{name}' is corrupted or not a valid PDF; obtain a readable copy."
        return document

    if len(document.text) < MIN_TEXT_CHARS:
        document.error = f"'{name}' has no usable text (empty or scanned); inspect it manually."
    elif len(document.text) > MAX_TEXT_CHARS:
        document.error = f"'{name}' is too long to analyse completely; review it manually."
    return document
