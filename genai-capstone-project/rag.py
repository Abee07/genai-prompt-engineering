"""
rag.py - Retrieval-Augmented Generation (RAG) pipeline.

Stack:
- PDF loading: PyPDF (`pypdf.PdfReader`)
- Chunking: LangChain (`RecursiveCharacterTextSplitter`)
- Embeddings: Google Gemini (`GoogleGenerativeAIEmbeddings`)
- Vector Database: FAISS (`langchain_community.vectorstores.FAISS`)
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_PDF_SIZE_MB,
    TOP_K_CHUNKS,
    VECTOR_STORE_DIR,
    get_embedding_dimensions,
    get_embedding_model,
    get_gemini_api_key,
)


class PDFProcessingError(RuntimeError):
    """Raised when an uploaded PDF cannot be validated or parsed."""


class RAGError(RuntimeError):
    """Raised when embedding generation or vector store operations fail."""


def compute_file_hash(file_bytes: bytes) -> str:
    """Return a SHA-256 hex digest for deduplicating uploaded PDFs."""
    return hashlib.sha256(file_bytes).hexdigest()


def extract_pdf_documents(
    file_bytes: bytes,
    filename: str,
    max_size_mb: int = MAX_PDF_SIZE_MB,
) -> tuple[list[Document], int]:
    """
    Extract text page-by-page from a PDF using PyPDF.

    Returns `(page_documents, total_page_count)` where each LangChain `Document`
    stores 1-indexed `page` and `source` metadata for citations.
    """
    if not file_bytes:
        raise PDFProcessingError(f"`{filename}` is empty.")

    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > max_size_mb:
        raise PDFProcessingError(
            f"`{filename}` is {size_mb:.1f} MB, exceeding the {max_size_mb} MB limit."
        )

    if not file_bytes.lstrip().startswith(b"%PDF"):
        raise PDFProcessingError(f"`{filename}` does not appear to be a valid PDF file.")

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise PDFProcessingError(f"Could not read `{filename}`: {exc}") from exc

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
            if decrypted == 0:
                raise PDFProcessingError(
                    f"`{filename}` is password-protected. Please upload an unlocked PDF."
                )
        except PDFProcessingError:
            raise
        except Exception as exc:
            raise PDFProcessingError(
                f"`{filename}` is encrypted and could not be opened."
            ) from exc

    total_pages = len(reader.pages)
    if total_pages == 0:
        raise PDFProcessingError(f"`{filename}` contains no pages.")

    docs: list[Document] = []
    for page_index, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": filename, "page": page_index},
                )
            )

    if not docs:
        raise PDFProcessingError(
            f"No selectable text was found in `{filename}`. "
            "It may be a scanned image-only PDF (OCR is not enabled)."
        )

    return docs, total_pages


def split_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split page-level documents into overlapping chunks for semantic retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(documents)
    for idx, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_id"] = idx
    return chunks


def get_gemini_embeddings(
    model: str | None = None,
    api_key: str | None = None,
    output_dimensionality: int | None = None,
) -> Embeddings:
    """Create a Google Gemini embedding model wrapper for LangChain."""
    resolved_key = api_key or get_gemini_api_key()
    if not resolved_key:
        raise RAGError(
            "Cannot generate PDF embeddings without `GEMINI_API_KEY`. "
            "Add your key to `.env` and restart the app."
        )
    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        kwargs: dict[str, Any] = {
            "model": model or get_embedding_model(),
            "api_key": resolved_key,
        }
        dims = (
            output_dimensionality
            if output_dimensionality is not None
            else get_embedding_dimensions()
        )
        if dims:
            kwargs["output_dimensionality"] = dims
        return GoogleGenerativeAIEmbeddings(**kwargs)
    except Exception as exc:
        raise RAGError(f"Failed to initialize Gemini embeddings: {exc}") from exc


class VectorKnowledgeBase:
    """
    Persistent FAISS vector store backed by LangChain and Gemini embeddings.

    Pass a custom `embeddings` object in tests to verify real FAISS indexing
    and similarity search offline without making API calls.
    """

    def __init__(
        self,
        index_dir: Path | str = VECTOR_STORE_DIR,
        embeddings: Embeddings | None = None,
        api_key: str | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.manifest_path = self.index_dir / "manifest.json"
        self._explicit_embeddings = embeddings
        self._api_key = api_key
        self._vector_store: FAISS | None = None
        self._manifest: dict[str, dict[str, Any]] = self._load_manifest()

    def _get_embeddings(self) -> Embeddings:
        if self._explicit_embeddings is not None:
            return self._explicit_embeddings
        return get_gemini_embeddings(api_key=self._api_key)

    def _load_manifest(self) -> dict[str, dict[str, Any]]:
        if not self.manifest_path.is_file():
            return {}
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_manifest(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(self._manifest, indent=2),
            encoding="utf-8",
        )

    def _index_exists_on_disk(self) -> bool:
        return (self.index_dir / "index.faiss").is_file() and (
            self.index_dir / "index.pkl"
        ).is_file()

    def _ensure_loaded(self) -> FAISS | None:
        if self._vector_store is not None:
            return self._vector_store
        if not self._index_exists_on_disk():
            return None
        try:
            self._vector_store = FAISS.load_local(
                str(self.index_dir),
                self._get_embeddings(),
                allow_dangerous_deserialization=True,
            )
            return self._vector_store
        except RAGError:
            raise
        except Exception as exc:
            raise RAGError(f"Could not load saved FAISS index: {exc}") from exc

    def has_documents(self) -> bool:
        """Return True if at least one document is indexed."""
        return bool(self._manifest) or self._vector_store is not None or self._index_exists_on_disk()

    def list_documents(self) -> list[dict[str, Any]]:
        """Return metadata for all currently indexed PDF documents."""
        return list(self._manifest.values())

    def add_pdf(self, file_bytes: bytes, filename: str) -> dict[str, Any]:
        """
        Parse, chunk, embed, and persist a PDF file in the FAISS vector store.

        Returns a summary dictionary with `filename`, `file_hash`, `page_count`,
        `chunk_count`, and `skipped` (True if already indexed).
        """
        safe_name = Path(filename).name.strip() or "uploaded.pdf"
        file_hash = compute_file_hash(file_bytes)

        if file_hash in self._manifest:
            entry = dict(self._manifest[file_hash])
            entry["skipped"] = True
            return entry

        page_docs, page_count = extract_pdf_documents(file_bytes, safe_name)
        chunks = split_documents(page_docs)
        if not chunks:
            raise PDFProcessingError(f"No text chunks could be created from `{safe_name}`.")

        for chunk in chunks:
            chunk.metadata["file_hash"] = file_hash

        embeddings = self._get_embeddings()
        try:
            existing = self._ensure_loaded()
            if existing is None:
                self._vector_store = FAISS.from_documents(chunks, embeddings)
            else:
                existing.add_documents(chunks)
                self._vector_store = existing

            self.index_dir.mkdir(parents=True, exist_ok=True)
            self._vector_store.save_local(str(self.index_dir))
        except RAGError:
            raise
        except Exception as exc:
            raise RAGError(
                f"Failed to create embeddings or update FAISS index for `{safe_name}`: {exc}"
            ) from exc

        entry = {
            "filename": safe_name,
            "file_hash": file_hash,
            "page_count": page_count,
            "chunk_count": len(chunks),
            "skipped": False,
        }
        self._manifest[file_hash] = {k: v for k, v in entry.items() if k != "skipped"}
        self._save_manifest()
        return entry

    def search(self, query: str, k: int = TOP_K_CHUNKS) -> list[dict[str, Any]]:
        """
        Retrieve the top-k most relevant chunks from FAISS with page citations.

        Converts FAISS L2 distance into a bounded relevance score in (0, 1]
        where higher values indicate closer matches.
        """
        cleaned = (query or "").strip()
        if not cleaned:
            return []

        store = self._ensure_loaded()
        if store is None:
            return []

        try:
            matches = store.similarity_search_with_score(cleaned, k=k)
        except Exception as exc:
            raise RAGError(f"Vector search failed: {exc}") from exc

        results: list[dict[str, Any]] = []
        for doc, distance in matches:
            dist_val = float(distance)
            relevance = 1.0 / (1.0 + max(dist_val, 0.0))
            results.append(
                {
                    "content": doc.page_content,
                    "source": doc.metadata.get("source", "Uploaded PDF"),
                    "page": doc.metadata.get("page", "?"),
                    "chunk_id": doc.metadata.get("chunk_id"),
                    "distance": dist_val,
                    "score": round(relevance, 4),
                }
            )
        return results

    def clear(self) -> None:
        """Delete the saved FAISS index and manifest from memory and disk."""
        self._vector_store = None
        self._manifest = {}
        if self.index_dir.exists():
            shutil.rmtree(self.index_dir, ignore_errors=True)
