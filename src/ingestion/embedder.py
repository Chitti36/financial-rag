"""
embedder.py — Phase 1 Ingestion

Embeds chunks using OpenAI text-embedding-3-small and upserts into ChromaDB.

Key rules:
- Embedding input: chunk_text + " " + chunk_summary
- ChromaDB 'documents' field stores chunk_text (raw text, for retrieval)
- keywords list → comma-separated string (ChromaDB requires scalar metadata)
- Uses upsert (not add) for idempotency on re-runs
- Collection metric: cosine (correct for OpenAI embeddings)
"""

import logging
import time
from pathlib import Path

import chromadb
from openai import OpenAI, RateLimitError

logger = logging.getLogger(__name__)

COLLECTION_NAME = "financial_docs"
EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 100


class Embedder:
    def __init__(self, openai_client: OpenAI, chroma_persist_dir: Path):
        """
        Initializes ChromaDB PersistentClient and gets-or-creates
        the 'financial_docs' collection with cosine similarity.
        """
        self.client = openai_client
        self.chroma = chromadb.PersistentClient(path=str(chroma_persist_dir))
        self.collection = self.chroma.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"ChromaDB collection '{COLLECTION_NAME}' ready at {chroma_persist_dir}. "
            f"Current count: {self.collection.count()}"
        )

    def embed_and_store(self, chunks: list) -> int:
        """
        Processes chunks in batches of BATCH_SIZE.
        Returns total number of chunks successfully stored.
        """
        total_stored = 0

        for batch_start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[batch_start : batch_start + BATCH_SIZE]

            # Build embedding inputs
            embedding_inputs = [
                chunk["chunk_text"] + " " + chunk.get("chunk_summary", "")
                for chunk in batch
            ]

            # Get embeddings with rate-limit retry
            try:
                embeddings = self._get_embeddings(embedding_inputs)
            except Exception as e:
                logger.error(f"Embedding batch {batch_start} failed: {e}")
                continue

            # Build ChromaDB upsert data
            ids = [chunk["chunk_id"] for chunk in batch]
            documents = [chunk["chunk_text"] for chunk in batch]
            metadatas = [self._build_chroma_metadata(chunk) for chunk in batch]

            try:
                self._upsert_batch(ids, embeddings, documents, metadatas)
                total_stored += len(batch)
                logger.info(
                    f"Upserted batch {batch_start}–{batch_start + len(batch) - 1} "
                    f"({len(batch)} chunks)"
                )
            except Exception as e:
                logger.error(f"ChromaDB upsert failed for batch {batch_start}: {e}")

        return total_stored

    def _get_embeddings(self, texts: list) -> list:
        """
        Calls OpenAI Embeddings API with exponential backoff on RateLimitError.
        Retries up to 3 times. Raises on final failure.
        """
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.embeddings.create(
                    input=texts,
                    model=EMBEDDING_MODEL,
                )
                return [item.embedding for item in response.data]
            except RateLimitError as e:
                if attempt == max_retries - 1:
                    raise
                wait = 2 ** attempt
                logger.warning(f"Rate limit hit, retrying in {wait}s... (attempt {attempt + 1})")
                time.sleep(wait)
            except Exception:
                raise

    def _build_chroma_metadata(self, chunk: dict) -> dict:
        """
        Converts a chunk dict to a ChromaDB-compatible metadata dict.
        All values must be str, int, float, or bool — no lists.

        Note: chunk_text goes in the 'documents' field of upsert, NOT here.
        Note: chunk_id is the document ID in ChromaDB, NOT a metadata field.
        """
        keywords = chunk.get("keywords", [])
        if isinstance(keywords, list):
            keywords_str = ",".join(str(k) for k in keywords)
        else:
            keywords_str = str(keywords)

        return {
            "chunk_summary": str(chunk.get("chunk_summary", "")),
            "company": str(chunk.get("company", "UNKNOWN")),
            "year": str(chunk.get("year", "UNKNOWN")),
            "doc_type": str(chunk.get("doc_type", "UNKNOWN")),
            "section": str(chunk.get("section", "")),
            "page": int(chunk.get("page", 0)),
            "doc_summary": str(chunk.get("doc_summary", "")),
            "keywords": keywords_str,
            "has_table": bool(chunk.get("has_table", False)),
            "table_truncated": bool(chunk.get("table_truncated", False)),
            "token_count": int(chunk.get("token_count", 0)),
        }

    def _upsert_batch(
        self,
        ids: list,
        embeddings: list,
        documents: list,
        metadatas: list,
    ) -> None:
        """
        Upserts a batch into ChromaDB. Using upsert (not add) ensures
        re-running ingestion on the same PDFs won't create duplicates.
        """
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
