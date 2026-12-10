from time import perf_counter


def retrieve(question, top_k, embedder, database):
    start = perf_counter()
    vector = embedder.encode([question])[0]
    embedded = perf_counter()
    matches = database.search(vector, top_k)
    searched = perf_counter()
    chunks = []
    for rank, (text, metadata, distance) in enumerate(matches, start=1):
        # Chroma reports cosine distance. Convert back to cosine similarity.
        chunks.append({
            "rank": rank, "text": text, "distance": distance, "similarity": 1 - distance,
            **{key: metadata[key] for key in ("chunk_id", "document_id", "filename", "page")},
        })
    return {
        "question": question, "embedding_dimensions": len(vector),
        "embedding_preview": vector[:10], "chunks": chunks,
        "embedding_ms": (embedded - start) * 1000, "search_ms": (searched - embedded) * 1000,
    }
