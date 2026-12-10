from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=3, ge=1, le=10)


class ChatRequest(Question):
    model: Literal["qwen2.5:3b", "qwen2.5:1.5b"] = "qwen2.5:3b"
    temperature: FiniteFloat = Field(default=0.2, ge=0, le=2)
    context_window: int = Field(default=2048, ge=512, le=4096)


class Health(BaseModel):
    status: Literal["ok"] = "ok"


class Models(BaseModel):
    installed: list[str]
    supported: list[str]
    available: bool
    detail: str | None = None


class Document(BaseModel):
    document_id: str
    filename: str
    extension: str
    pages: int
    chunks: int
    embedding_dimensions: int
    processing_ms: float


class Source(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page: int
    rank: int


class Match(Source):
    text: str
    distance: float
    similarity: float


class Retrieval(BaseModel):
    question: str
    embedding_dimensions: int
    embedding_preview: list[float]
    chunks: list[Match]
    embedding_ms: float
    search_ms: float


class Message(BaseModel):
    role: Literal["system", "user"]
    content: str


class Debug(BaseModel):
    question: str
    model: str
    messages: list[Message]
    retrieval: Retrieval | None = None
    generation_ms: float
    total_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class Answer(BaseModel):
    answer: str
    sources: list[Source]
    debug: Debug


class Comparison(BaseModel):
    normal: Answer
    rag: Answer
