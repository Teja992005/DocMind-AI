import os

import pytest


@pytest.mark.skipif(os.getenv("DOCMIND_TEST_MINILM") != "1", reason="opt in to real MiniLM weights")
def test_real_minilm_embeddings():
    import torch

    from backend.services.embeddings import Embedder

    embedder = Embedder()
    vectors = embedder.encode(["learning allowance", "course reimbursement"])
    model = embedder.model
    assert len(vectors) == 2
    assert all(len(vector) == 384 for vector in vectors)
    assert sum(value * value for value in vectors[0]) == pytest.approx(1)
    assert torch.version.cuda is None
    assert embedder.encode(["learning allowance"])[0] == pytest.approx(vectors[0], abs=1e-6)
    assert embedder.model is model
