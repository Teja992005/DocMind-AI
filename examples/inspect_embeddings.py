"""Run from the project root with python -m examples.inspect_embeddings."""

import argparse
import json
from math import fsum, sqrt

from backend.config import DATA_DIR
from backend.services.embeddings import Embedder
from backend.services.vector_db import VectorDB

QUESTION = "What is the annual learning allowance at Aster Quay Robotics?"
HANDBOOK = "aster-quay-policies.txt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-text", help="Embed an earlier chunk copied from the debug panel.")
    args = parser.parse_args()

    embedder = Embedder()
    question_vector = embedder.encode([QUESTION])[0]
    if args.chunk_text:
        show_comparison(question_vector, embedder.encode([args.chunk_text])[0], "copied text")
        return

    chroma_path = DATA_DIR / "chroma"
    if not (chroma_path / "chroma.sqlite3").is_file():
        raise SystemExit("Upload the sample handbook in DocMind first.")
    database = VectorDB(chroma_path)

    # Find the best chunk within this handbook and request its stored embedding.
    matches = database.engine.query(
        database.collection_id, ids=None, query_embeddings=[question_vector],
        n_results=1, where=json.dumps({"filename": HANDBOOK}),
        include=["embeddings", "distances"],
    )
    if not matches.ids[0]:
        raise SystemExit(f"Upload {HANDBOOK} in DocMind first.")
    chunk_id = matches.ids[0][0]
    chunk_vector = list(matches.embeddings[0][0])
    distance = matches.distances[0][0]
    show_comparison(question_vector, chunk_vector, chunk_id)
    print(f"Cosine distance from Chroma: {distance:.4f}")
    print(f"Cosine similarity from Chroma (1 - distance): {1 - distance:.4f}")


def show_comparison(question_vector, chunk_vector, chunk_label):
    print(f"Question vector ({len(question_vector)} numbers):")
    print(question_vector)
    print(f"Handbook chunk {chunk_label} ({len(chunk_vector)} numbers):")
    print(chunk_vector)

    # The full formula also works for vectors whose lengths differ from 1.
    dot = fsum(q * c for q, c in zip(question_vector, chunk_vector, strict=True))
    question_length = sqrt(fsum(q * q for q in question_vector))
    chunk_length = sqrt(fsum(c * c for c in chunk_vector))
    cosine = dot / (question_length * chunk_length)
    print(f"Vector lengths: {question_length:.8f}, {chunk_length:.8f}")
    print(f"Cosine similarity calculated in Python: {cosine:.4f}")


if __name__ == "__main__":
    main()
