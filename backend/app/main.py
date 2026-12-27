"""FastAPI application. Docs at /docs, React build (if present) at /."""
import logging
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import config
from .rag import RagPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI(title="FinBase Customer Support Assistant", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=[config.FRONTEND_URL],
                   allow_methods=["*"], allow_headers=["*"])


class ChatRequest(BaseModel):
    question: str = Field(max_length=500, examples=["What is the UPI daily limit?"])
    conversation_id: str = Field("default", max_length=64)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("Question cannot be empty")
        return value.strip()


@lru_cache
def pipeline():
    return RagPipeline()


@app.get("/api/health")
def health():
    try:
        return {"status": "ok", "chunks": len(pipeline().retriever.chunks),
                "llm_configured": bool(config.GEMINI_API_KEY)}
    except RuntimeError as error:
        raise HTTPException(503, str(error))


@app.post("/api/chat")
def chat(request: ChatRequest):
    try:
        return pipeline().ask(request.question, request.conversation_id)
    except Exception:
        logging.exception("Chat request failed")
        raise HTTPException(503, "The knowledge base is unavailable. Please try again shortly.")


@app.delete("/api/chat/{conversation_id}")
def reset(conversation_id: str):
    pipeline().reset(conversation_id)
    return {"status": "cleared"}


if config.FRONTEND_DIST.exists():   # must stay last so it does not hide the API routes
    app.mount("/", StaticFiles(directory=config.FRONTEND_DIST, html=True), name="ui")
