import hashlib
from time import perf_counter

from backend.errors import AppError
from backend.services.chunking import split_pages
from backend.services.document_loader import extract_pages, validate_upload


class Documents:
    def __init__(self, directory, db, embedder):
        self.directory = directory
        self.db = db
        self.embedder = embedder

    def ingest(self, filename, content):
        started = perf_counter()
        name, extension = validate_upload(filename, content)
        document_id = hashlib.sha256(content).hexdigest()
        with self.db.lock:
            if self.db.has(document_id):
                raise AppError(409, "These file contents are already indexed.")
            pages = extract_pages(extension, content)
            chunks = split_pages(pages)
            if not chunks:
                raise AppError(400, "No extractable text found. Scanned PDFs need OCR first.")
            vectors = self.embedder.encode([text for _, text in chunks])
            info = {
                "document_id": document_id, "filename": name, "extension": extension,
                "pages": len(pages), "chunks": len(chunks), "embedding_dimensions": len(vectors[0]),
            }
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / document_id
            try:
                path.write_bytes(content)
                self.db.add(info, chunks, vectors)
                info["processing_ms"] = round((perf_counter() - started) * 1000, 2)
                self.db.record_processing_time(document_id, info["processing_ms"])
            except Exception:
                self.db.delete(document_id)
                path.unlink(missing_ok=True)
                raise
        return info

    def list(self):
        with self.db.lock:
            return self.db.list()

    def delete(self, document_id):
        with self.db.lock:
            if not self.db.has(document_id):
                raise AppError(404, "Document not found.")
            # Remove the saved original first. A failed index deletion can be retried.
            (self.directory / document_id).unlink(missing_ok=True)
            self.db.delete(document_id)
