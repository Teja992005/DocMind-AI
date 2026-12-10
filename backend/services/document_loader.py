from pathlib import Path

from backend.config import MAX_UPLOAD
from backend.errors import AppError


def validate_upload(filename, content):
    # Strip client-side paths and keep the original display name.
    name = Path((filename or "").replace("\\", "/")).name
    extension = Path(name).suffix.lower()
    if extension not in {".pdf", ".txt"} or len(name) > 255:
        raise AppError(400, "Upload a PDF or TXT file with a valid filename.")
    if not content:
        raise AppError(400, "The file is empty.")
    if len(content) > MAX_UPLOAD:
        raise AppError(413, "Files must be 20 MiB or smaller.")
    return name, extension


def extract_pages(extension, content):
    """Return one (page number, text) pair per page; TXT is one logical page."""
    try:
        if extension == ".txt":
            return [(1, content.decode("utf-8-sig"))]

        import pymupdf

        with pymupdf.open(stream=content, filetype="pdf") as document:
            if not document.is_pdf or document.needs_pass:
                raise AppError(400, "Upload an unlocked PDF.")
            return [(page.number + 1, page.get_text(sort=True)) for page in document]
    except (UnicodeError, RuntimeError, ValueError) as exc:
        raise AppError(400, "Could not read the file. Use a valid PDF or UTF-8 TXT.") from exc
