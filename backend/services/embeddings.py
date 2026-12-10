import os
from threading import Lock

from backend.config import CPU_THREADS, DATA_DIR, EMBEDDING_MODEL
from backend.errors import AppError


class Embedder:
    def __init__(self):
        self.model = None
        self.lock = Lock()

    def encode(self, texts):
        with self.lock:
            if self.model is None:
                try:
                    import torch
                    from sentence_transformers import SentenceTransformer

                    torch.set_num_threads(CPU_THREADS)
                    self.model = SentenceTransformer(
                        EMBEDDING_MODEL, device="cpu",
                        cache_folder=os.getenv("DOCMIND_MODEL_CACHE", str(DATA_DIR / "models")),
                        model_kwargs={"use_safetensors": True},
                    )
                except (OSError, RuntimeError, ImportError) as exc:
                    raise AppError(503, "Could not load MiniLM. Check model cache, network and CPU dependencies.") from exc

            # Both indexing and queries use the same vector space and unit normalization.
            return self.model.encode(
                texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False
            ).tolist()
