import logging
from typing import Annotated

from fastapi import APIRouter, Path, UploadFile

from backend.config import MAX_UPLOAD, MODELS
from backend.errors import AppError
from backend.schemas import Answer, ChatRequest, Comparison, Document, Health, Models, Question, Retrieval
from backend.services.retrieval import retrieve

logger = logging.getLogger(__name__)


def create_router(documents, chat, ollama, embedder, database):
    router = APIRouter(prefix="/api")

    @router.get("/health", response_model=Health)
    def health():
        return Health()

    @router.get("/models", response_model=Models)
    def models():
        try:
            return Models(installed=ollama.models(), supported=list(MODELS), available=True)
        except AppError as exc:
            return Models(installed=[], supported=list(MODELS), available=False, detail=str(exc))

    @router.post("/documents/upload", response_model=Document, status_code=201)
    def upload(file: UploadFile):
        document = documents.ingest(file.filename, file.file.read(MAX_UPLOAD + 1))
        logger.info("Indexed document %s with %d chunks", document["document_id"], document["chunks"])
        return document

    @router.get("/documents", response_model=list[Document])
    def list_documents():
        return documents.list()

    @router.delete("/documents/{document_id}", status_code=204)
    def delete(document_id: Annotated[str, Path(pattern=r"^[a-f0-9]{64}$")]):
        documents.delete(document_id)
        logger.info("Deleted document %s", document_id)

    @router.post("/chat/normal", response_model=Answer)
    def normal(request: ChatRequest):
        return chat.normal(request)

    @router.post("/chat/rag", response_model=Answer)
    def rag(request: ChatRequest):
        return chat.rag(request)

    @router.post("/chat/compare", response_model=Comparison)
    def compare(request: ChatRequest):
        return chat.compare(request)

    @router.post("/retrieve", response_model=Retrieval)
    def search(request: Question):
        return retrieve(request.question, request.top_k, embedder, database)

    return router
