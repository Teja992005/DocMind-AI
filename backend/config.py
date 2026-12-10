import os
from pathlib import Path

DATA_DIR = Path(os.getenv("DOCMIND_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
OLLAMA_URL = os.getenv("DOCMIND_OLLAMA_URL", "http://localhost:11434")
MODELS = ("qwen2.5:3b", "qwen2.5:1.5b")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = int(os.getenv("DOCMIND_CHUNK_SIZE", "150"))
CHUNK_OVERLAP = int(os.getenv("DOCMIND_CHUNK_OVERLAP", "30"))
MAX_UPLOAD = 20 * 1024 * 1024
MIN_SIMILARITY = 0.25
CPU_THREADS = 2
CONTEXT_WINDOW = 2048
FRONTEND_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
