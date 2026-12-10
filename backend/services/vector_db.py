import json
from threading import RLock

import chromadb_rust_bindings as chroma


class VectorDB:
    def __init__(self, directory):
        self.lock = RLock()
        directory.mkdir(parents=True, exist_ok=True)
        # Use the embedded Chroma engine shipped in the pinned chromadb wheel.
        # It handles local persistence without the Python server's gRPC telemetry imports.
        self.engine = chroma.Bindings(
            allow_reset=False,
            sqlite_db_config=chroma.SqliteDBConfig(
                hash_type=chroma.MigrationHash.MD5,
                migration_mode=chroma.MigrationMode.Apply,
                url=str(directory / "chroma.sqlite3"),
            ),
            hnsw_cache_size=16,
            persist_path=str(directory),
        )
        collection = self.engine.create_collection(
            "docmind_minilm", json.dumps({"hnsw": {"space": "cosine"}}), get_or_create=True
        )
        self.collection_id = str(collection.id)

    def add(self, info, chunks, vectors):
        ids = [f"{info['document_id']}:{index}" for index in range(1, len(chunks) + 1)]
        # Repeat document metadata on each row so retrieval can cite the source directly.
        metadata = [
            {**info, "page": page, "chunk_id": chunk_id}
            for chunk_id, (page, _) in zip(ids, chunks, strict=True)
        ]
        for start in range(0, len(ids), 128):
            batch = slice(start, start + 128)
            self.engine.add(
                collection_id=self.collection_id, ids=ids[batch],
                documents=[text for _, text in chunks[batch]],
                metadatas=metadata[batch], embeddings=vectors[batch],
            )

    def record_processing_time(self, document_id, processing_ms):
        # Chroma merges metadata fields on update. The first chunk is the catalog row.
        self.engine.update(
            self.collection_id, ids=[f"{document_id}:1"], metadatas=[{"processing_ms": processing_ms}]
        )

    def has(self, document_id):
        return bool(self.engine.get(self.collection_id, ids=[f"{document_id}:1"], include=[]).ids)

    def list(self):
        entries = self.engine.get(self.collection_id, include=["metadatas"]).metadatas
        documents = [row for row in entries if row["chunk_id"].endswith(":1")]
        return sorted(documents, key=lambda row: (row["filename"].casefold(), row["document_id"]))

    def delete(self, document_id):
        self.engine.delete(self.collection_id, where=json.dumps({"document_id": document_id}))

    def search(self, vector, top_k):
        with self.lock:
            count = min(top_k, self.engine.count(self.collection_id))
            if not count:
                return []
            rows = self.engine.query(
                self.collection_id, ids=None, query_embeddings=[vector], n_results=count,
                include=["documents", "metadatas", "distances"],
            )
        return list(zip(rows.documents[0], rows.metadatas[0], rows.distances[0], strict=True))
