from __future__ import annotations

import hashlib
import logging
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from docx import Document
from pypdf import PdfReader
from tqdm import tqdm

try:
    from .config import AppConfig, configure_logging, ensure_directories
    from .embeddings import GeminiEmbeddingFunction
except ImportError:
    from config import AppConfig, configure_logging, ensure_directories
    from embeddings import GeminiEmbeddingFunction


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExtractedPage:
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class TextChunk:
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class IngestionStats:
    documents_processed: int
    pages_extracted: int
    chunks_created: int
    chunks_added: int
    skipped_duplicates: int
    collection_count: int


class DocumentIngestor:
    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig.load()
        ensure_directories()

    def ingest_directory(self, data_dir: Path | None = None) -> IngestionStats:
        source_dir = data_dir or self.config.data_dir
        files = sorted(
            path for path in source_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".pdf", ".docx", ".txt"}
        )
        return self.ingest_files(files)

    def ingest_uploaded_file(self, uploaded_file: Any) -> IngestionStats:
        safe_name = Path(uploaded_file.name).name
        target = self.config.data_dir / safe_name
        with target.open("wb") as handle:
            handle.write(uploaded_file.getbuffer())
        logger.info("Saved uploaded document to %s", target)
        return self.ingest_files([target])

    def ingest_files(self, files: list[Path]) -> IngestionStats:
        if not self.config.has_api_key:
            raise RuntimeError("GEMINI_API_KEY is missing. Add it to .env before indexing documents.")

        collection = self._collection()
        documents_processed = 0
        pages: list[ExtractedPage] = []

        for file_path in tqdm(files, desc="Extracting documents"):
            extracted = self.extract_document(file_path)
            if extracted:
                documents_processed += 1
                pages.extend(extracted)

        chunks = self.chunk_pages(pages)
        added, duplicates = self.save_chunks(collection, chunks)

        return IngestionStats(
            documents_processed=documents_processed,
            pages_extracted=len(pages),
            chunks_created=len(chunks),
            chunks_added=added,
            skipped_duplicates=duplicates,
            collection_count=collection.count(),
        )

    def extract_document(self, file_path: Path) -> list[ExtractedPage]:
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            return self.extract_pdf(file_path)
        if suffix == ".docx":
            return self.extract_docx(file_path)
        if suffix == ".txt":
            return self.extract_txt(file_path)
        logger.warning("Unsupported file skipped: %s", file_path)
        return []

    def extract_pdf(self, file_path: Path) -> list[ExtractedPage]:
        pages: list[ExtractedPage] = []
        try:
            reader = PdfReader(str(file_path))
            for index, page in enumerate(reader.pages, start=1):
                text = self._normalize_text(page.extract_text() or "")
                if text:
                    pages.append(self._page(text, file_path.name, index))
        except Exception as exc:
            logger.exception("Failed to read PDF %s", file_path)
            raise RuntimeError(f"Could not extract PDF {file_path.name}: {exc}") from exc
        return pages

    def extract_docx(self, file_path: Path) -> list[ExtractedPage]:
        try:
            document = Document(str(file_path))
            paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
            text = self._normalize_text("\n\n".join(paragraphs))
        except Exception as exc:
            logger.exception("Failed to read DOCX %s", file_path)
            raise RuntimeError(f"Could not extract DOCX {file_path.name}: {exc}") from exc
        return [self._page(text, file_path.name, 1)] if text else []

    def extract_txt(self, file_path: Path) -> list[ExtractedPage]:
        text = self._normalize_text(file_path.read_text(encoding="utf-8", errors="ignore"))
        return [self._page(text, file_path.name, 1)] if text else []

    def chunk_pages(self, pages: list[ExtractedPage]) -> list[TextChunk]:
        chunks: list[TextChunk] = []
        for page in pages:
            for chunk_text, start, end in self._recursive_chunks(page.text):
                chunk_id = self._chunk_id(page.metadata["source"], page.metadata["page"], start, chunk_text)
                chunks.append(
                    TextChunk(
                        text=chunk_text,
                        metadata={
                            **page.metadata,
                            "chunk_id": chunk_id,
                            "chunk_range": f"{start}-{end}",
                        },
                    )
                )
        return chunks

    def save_chunks(self, collection: Collection, chunks: list[TextChunk]) -> tuple[int, int]:
        if not chunks:
            return 0, 0

        existing_ids = set(collection.get(include=[])["ids"])
        new_chunks = [chunk for chunk in chunks if chunk.metadata["chunk_id"] not in existing_ids]
        duplicates = len(chunks) - len(new_chunks)

        if not new_chunks:
            return 0, duplicates

        collection.add(
            ids=[chunk.metadata["chunk_id"] for chunk in new_chunks],
            documents=[chunk.text for chunk in new_chunks],
            metadatas=[chunk.metadata for chunk in new_chunks],
        )
        logger.info("Indexed %s chunks; skipped %s duplicates", len(new_chunks), duplicates)
        return len(new_chunks), duplicates

    def reset_database(self) -> None:
        if self.config.db_dir.exists():
            shutil.rmtree(self.config.db_dir)
        self.config.db_dir.mkdir(parents=True, exist_ok=True)

    def _collection(self) -> Collection:
        client = chromadb.PersistentClient(path=str(self.config.db_dir))
        embedding_fn = GeminiEmbeddingFunction(
            api_key=self.config.gemini_api_key,
            model_name=self.config.embedding_model,
        )
        try:
            return client.get_or_create_collection(
                name=self.config.collection_name,
                embedding_function=embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )
        except ValueError as exc:
            if "embedding function" not in str(exc):
                raise
            try:
                existing = client.get_collection(name=self.config.collection_name)
                existing_count = existing.count()
            except Exception:
                existing_count = 0
            if existing_count == 0:
                client.delete_collection(name=self.config.collection_name)
                return client.get_or_create_collection(
                    name=self.config.collection_name,
                    embedding_function=embedding_fn,
                    metadata={"hnsw:space": "cosine"},
                )
            raise RuntimeError(
                "The existing ChromaDB collection was created with a different embedding function. "
                "Use the app's 'Re-index From Scratch' button or delete the db folder, then run ingestion again."
            ) from exc

    def _page(self, text: str, source: str, page: int) -> ExtractedPage:
        return ExtractedPage(
            text=text,
            metadata={
                "source": source,
                "page": page,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )

    def _recursive_chunks(self, text: str) -> list[tuple[str, int, int]]:
        size = self.config.chunk_size
        overlap = self.config.chunk_overlap
        chunks: list[tuple[str, int, int]] = []
        start = 0

        while start < len(text):
            end = min(start + size, len(text))
            split_at = self._best_split(text, start, end) if end < len(text) else end
            chunk = text[start:split_at].strip()
            if chunk:
                chunks.append((chunk, start, split_at))
            if split_at >= len(text):
                break
            start = max(split_at - overlap, start + 1)

        return chunks

    @staticmethod
    def _best_split(text: str, start: int, end: int) -> int:
        window = text[start:end]
        for separator in ("\n\n", "\n", ". ", " "):
            position = window.rfind(separator)
            if position > len(window) * 0.55:
                return start + position + len(separator)
        return end

    @staticmethod
    def _normalize_text(text: str) -> str:
        lines = [" ".join(line.split()) for line in text.splitlines()]
        return "\n".join(line for line in lines if line).strip()

    @staticmethod
    def _chunk_id(source: str, page: int, start: int, text: str) -> str:
        digest = hashlib.sha256(f"{source}:{page}:{start}:{text}".encode("utf-8")).hexdigest()[:24]
        return f"{Path(source).stem}-{page}-{start}-{digest}"


def main() -> None:
    configure_logging()
    try:
        stats = DocumentIngestor().ingest_directory()
    except RuntimeError as exc:
        print(f"Error: {exc}")
        if "GEMINI_API_KEY" in str(exc):
            print("Open .env and set GEMINI_API_KEY to your Google Gemini API key, then run ingestion again.")
        raise SystemExit(1) from exc
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc
    print(f"Documents processed: {stats.documents_processed}")
    print(f"Pages extracted: {stats.pages_extracted}")
    print(f"Chunks created: {stats.chunks_created}")
    print(f"New chunks added: {stats.chunks_added}")
    print(f"Duplicates skipped: {stats.skipped_duplicates}")
    print(f"Collection count: {stats.collection_count}")


if __name__ == "__main__":
    main()
