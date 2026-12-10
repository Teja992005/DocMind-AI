from backend.config import CHUNK_OVERLAP, CHUNK_SIZE


def split_pages(pages, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Slide a word window separately over each page so citations stay accurate."""
    if not 0 <= overlap < size:
        raise ValueError("Chunk size must be positive and overlap smaller than the chunk size.")
    chunks = []
    for page, text in pages:
        words = text.split()
        for start in range(0, len(words), size - overlap):
            end = start + size
            chunks.append((page, " ".join(words[start:end])))
            if end >= len(words):
                break
    return chunks
