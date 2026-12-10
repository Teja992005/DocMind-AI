import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import DATA_DIR, FRONTEND_ORIGINS
from backend.errors import AppError
from backend.routes import create_router
from backend.services.documents import Documents
from backend.services.embeddings import Embedder
from backend.services.ollama import Ollama
from backend.services.rag import Chat
from backend.services.vector_db import VectorDB

logger = logging.getLogger("uvicorn.error")


def create_app(directory=DATA_DIR, embedder=None, ollama=None):
    database = VectorDB(directory / "chroma")
    embedder = embedder if embedder is not None else Embedder()
    ollama = ollama if ollama is not None else Ollama()
    app = FastAPI(title="DocMind AI")
    app.add_middleware(
        CORSMiddleware, allow_origins=FRONTEND_ORIGINS,
        allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"],
    )

    @app.exception_handler(AppError)
    async def app_error(request: Request, exc: AppError):
        logger.warning("%s %s: %s", request.method, request.url.path, exc)
        return JSONResponse(status_code=exc.status, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        logger.error("Failed request %s", request.url.path, exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": "Local processing failed. Check the backend log."})

    documents = Documents(directory / "uploads", database, embedder)
    app.include_router(create_router(documents, Chat(ollama, embedder, database), ollama, embedder, database))
    return app
