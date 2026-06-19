from __future__ import annotations

import os
import warnings
from typing import Any, Sequence

warnings.filterwarnings("ignore", message=".*google\\.generativeai.*", category=FutureWarning)

import google.generativeai as genai
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings


class GeminiEmbeddingFunction(EmbeddingFunction[Documents]):
    """Chroma-compatible Gemini embedding adapter.

    ChromaDB's bundled Google embedding wrapper can be sensitive to Google SDK
    version changes. This adapter calls Gemini directly and returns the plain
    embedding matrix Chroma expects.
    """

    def __init__(self, api_key: str, model_name: str) -> None:
        self.api_key = api_key
        self.model_name = self._clean_model_name(model_name)
        self._working_model_name: str | None = None
        genai.configure(api_key=api_key)

    def __call__(self, input: Documents) -> Embeddings:
        return self._embed(input, task_type="retrieval_document")

    def embed_query(self, input: Documents) -> Embeddings:
        return self._embed(input, task_type="retrieval_query")

    @staticmethod
    def name() -> str:
        return "gemini_text_embedding_004"

    def get_config(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "GeminiEmbeddingFunction":
        api_key = os.getenv("GEMINI_API_KEY", "")
        return GeminiEmbeddingFunction(api_key=api_key, model_name=str(config["model_name"]))

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> list[str]:
        return ["cosine"]

    def _embed(self, input: Documents, task_type: str) -> Embeddings:
        texts = self._as_list(input)
        if not texts:
            return []

        last_error: Exception | None = None
        candidates = [self._working_model_name] if self._working_model_name else self._model_candidates()
        for model_name in [candidate for candidate in candidates if candidate]:
            try:
                embeddings = self._embed_with_model(texts, task_type, model_name)
                self._working_model_name = model_name
                return embeddings
            except Exception as exc:
                last_error = exc
                if not self._is_model_not_found_error(exc):
                    raise

        if last_error:
            raise RuntimeError(
                "No supported Gemini embedding model was available for this API key. "
                "Tried text-embedding-004 and embedding-001 variants. "
                f"Last error: {last_error}"
            ) from last_error
        return []

    def _embed_with_model(self, texts: list[str], task_type: str, model_name: str) -> Embeddings:
        try:
            response = genai.embed_content(
                model=model_name,
                content=texts,
                task_type=task_type,
            )
            embeddings = response.get("embedding", [])
            if embeddings and isinstance(embeddings[0], list):
                return embeddings
            if embeddings:
                return [embeddings]
        except Exception:
            return [self._embed_one(text, task_type, model_name) for text in texts]

        return [self._embed_one(text, task_type, model_name) for text in texts]

    def _embed_one(self, text: str, task_type: str, model_name: str) -> list[float]:
        response = genai.embed_content(
            model=model_name,
            content=text,
            task_type=task_type,
        )
        embedding = response.get("embedding", [])
        return embedding if isinstance(embedding, list) else list(embedding)

    def _model_candidates(self) -> list[str]:
        cleaned = self._clean_model_name(self.model_name)
        without_prefix = cleaned.removeprefix("models/")
        candidates = [
            cleaned,
            without_prefix,
            f"models/{without_prefix}",
            "gemini-embedding-001",
            "models/gemini-embedding-001",
            "gemini-embedding-2",
            "models/gemini-embedding-2",
            "gemini-embedding-2-preview",
            "models/gemini-embedding-2-preview",
            "text-embedding-004",
            "models/text-embedding-004",
            "embedding-001",
            "models/embedding-001",
        ]
        unique: list[str] = []
        for candidate in candidates:
            if candidate and candidate not in unique:
                unique.append(candidate)
        return unique

    @staticmethod
    def _clean_model_name(model_name: str) -> str:
        return model_name.strip()

    @staticmethod
    def _is_model_not_found_error(exc: Exception) -> bool:
        text = str(exc).lower()
        return "404" in text or "not found" in text or "not supported for embedcontent" in text

    @staticmethod
    def _as_list(input: Sequence[str] | str) -> list[str]:
        if isinstance(input, str):
            return [input]
        return [str(item) for item in input]
