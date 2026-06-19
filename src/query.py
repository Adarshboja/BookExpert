from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Any

import chromadb
warnings.filterwarnings("ignore", message=".*google\\.generativeai.*", category=FutureWarning)
import google.generativeai as genai
from chromadb.api.models.Collection import Collection

try:
    from .config import AppConfig, ensure_directories
    from .embeddings import GeminiEmbeddingFunction
except ImportError:
    from config import AppConfig, ensure_directories
    from embeddings import GeminiEmbeddingFunction


logger = logging.getLogger(__name__)

GROUNDING_PROMPT = """You are a professional document assistant.

Use ONLY the provided context.

Write answers in clean Markdown.
Use short paragraphs for summaries.
Use bullet points for lists such as skills, projects, features, experience, or document contents.
Put each bullet on its own line.
Keep citations at the end of the exact bullet or sentence they support.

If the answer is unavailable in the context, respond:
'I cannot find the answer in the provided documents.'

Never use external knowledge.
Always cite sources using this format: (Source: filename, Page N)."""


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source: str
    page: int
    chunk_id: str
    distance: float

    @property
    def relevance(self) -> float:
        return max(0.0, 1.0 - self.distance)

    @property
    def citation(self) -> str:
        return f"Source: {self.source}, Page {self.page}"


@dataclass(frozen=True)
class RAGAnswer:
    answer: str
    citations: list[str]
    chunks: list[RetrievedChunk]
    prompt: str


class RAGPipeline:
    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig.load()
        ensure_directories()
        if self.config.has_api_key:
            genai.configure(api_key=self.config.gemini_api_key)

    def answer(self, question: str, top_k: int | None = None) -> RAGAnswer:
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")
        if not self.config.has_api_key:
            raise RuntimeError("GEMINI_API_KEY is missing. Add it to .env before asking questions.")

        chunks = self.retrieve(question, top_k or self.config.top_k)
        if not chunks:
            answer = "I cannot find the answer in the provided documents."
            return RAGAnswer(answer=answer, citations=[], chunks=[], prompt="")

        prompt = self._build_prompt(question, chunks)
        model = genai.GenerativeModel(self.config.generation_model)
        response = model.generate_content(prompt)
        text = getattr(response, "text", "").strip() or "I cannot find the answer in the provided documents."

        return RAGAnswer(
            answer=text,
            citations=sorted({chunk.citation for chunk in chunks}),
            chunks=chunks,
            prompt=prompt,
        )

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        collection = self._collection()
        if collection.count() == 0:
            return []

        results = collection.query(
            query_texts=[question],
            n_results=min(top_k or self.config.top_k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        chunks: list[RetrievedChunk] = []
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for document, metadata, distance in zip(documents, metadatas, distances):
            if distance is not None and distance > self.config.relevance_threshold:
                continue
            chunks.append(self._to_chunk(document, metadata, float(distance or 0.0)))

        return chunks

    def database_stats(self) -> dict[str, Any]:
        try:
            client = chromadb.PersistentClient(path=str(self.config.db_dir))
            collection = client.get_collection(name=self.config.collection_name)
            rows = collection.get(include=["metadatas"])
        except Exception:
            return {"documents": 0, "chunks": 0, "sources": []}

        sources = sorted({meta.get("source", "Unknown") for meta in rows.get("metadatas", []) if meta})
        return {"documents": len(sources), "chunks": len(rows.get("ids", [])), "sources": sources}

    def _collection(self) -> Collection:
        client = chromadb.PersistentClient(path=str(self.config.db_dir))
        embedding_fn = GeminiEmbeddingFunction(
            api_key=self.config.gemini_api_key,
            model_name=self.config.embedding_model,
        )
        return client.get_or_create_collection(
            name=self.config.collection_name,
            embedding_function=embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def _build_prompt(self, question: str, chunks: list[RetrievedChunk]) -> str:
        context = "\n\n---\n\n".join(
            f"[Source: {chunk.source}, Page: {chunk.page}, Chunk: {chunk.chunk_id}]\n{chunk.text}"
            for chunk in chunks
        )
        return (
            f"{GROUNDING_PROMPT}\n\n"
            f"CONTEXT INFORMATION:\n{context}\n\n"
            f"USER QUESTION: {question}\n\n"
            "GROUNDED ANSWER:"
        )

    @staticmethod
    def _to_chunk(document: str, metadata: dict[str, Any], distance: float) -> RetrievedChunk:
        return RetrievedChunk(
            text=document,
            source=str(metadata.get("source", "Unknown")),
            page=int(metadata.get("page", 1)),
            chunk_id=str(metadata.get("chunk_id", "unknown")),
            distance=distance,
        )
