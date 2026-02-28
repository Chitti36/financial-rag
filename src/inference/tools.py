"""
tools.py — Phase 2 Inference

Implements the 4 tools available to the ReAct agent:
  1. search_financial_docs  — hybrid vector + keyword search
  2. fetch_chunk_text       — retrieve full text of a specific chunk
  3. extract_number         — regex + LLM extraction of a numeric value
  4. calculate              — safe arithmetic (no eval())

Also exports build_tool_schemas() for use by FinancialAgent.

IMPORTANT: This file never reads PDFs or calls embedding for ingestion.
           The only embedding call here is to encode a search query.
"""

import json
import logging
import re
from pathlib import Path

import chromadb
from openai import OpenAI
from simpleeval import InvalidExpression, simple_eval

logger = logging.getLogger(__name__)

COLLECTION_NAME = "financial_docs"
EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_K = 5
MAX_K = 8
VECTOR_WEIGHT = 0.7
KEYWORD_WEIGHT = 0.3

STOP_WORDS = {
    "the", "a", "an", "of", "in", "for", "is", "was", "what",
    "how", "did", "do", "does", "and", "or", "to", "from",
}

NUMBER_PATTERN = re.compile(
    r'\$?([\d,]+\.?\d*)\s*(billion|million|thousand|B|M|K|%)?',
    re.IGNORECASE,
)

UNIT_MAP = {
    "b": "billion",
    "m": "million",
    "k": "thousand",
    "%": "%",
}

SAFE_EXPR_PATTERN = re.compile(r'^[\d\s\.\+\-\*\/\(\)\%]+$')


class FinancialTools:
    def __init__(self, openai_client: OpenAI, chroma_persist_dir: Path):
        """
        Opens the ChromaDB collection built by Phase 1 (read-only use at inference).
        Initializes the session-level query cache.
        """
        self.client = openai_client
        self.chroma = chromadb.PersistentClient(path=str(chroma_persist_dir))
        self.collection = self.chroma.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._cache: dict = {}
        logger.info(
            f"FinancialTools ready. ChromaDB '{COLLECTION_NAME}' has "
            f"{self.collection.count()} chunks."
        )

    # ------------------------------------------------------------------
    # Tool 1: search_financial_docs
    # ------------------------------------------------------------------

    def search_financial_docs(
        self,
        query: str,
        filters: dict | None = None,
        k: int = DEFAULT_K,
    ) -> list:
        """
        Hybrid search: vector similarity + keyword match re-ranking.

        Returns list of dicts with keys:
          chunk_id, chunk_summary, score, matched_keywords,
          page, section, company, year, doc_type

        Does NOT return chunk_text (too many tokens).
        Use fetch_chunk_text() when exact wording or numbers are needed.
        """
        k = min(max(k, 1), MAX_K)

        # Session cache: avoid re-embedding the same query
        cache_key = (query, frozenset((filters or {}).items()), k)
        if cache_key in self._cache:
            logger.debug(f"Cache hit for query: {query!r}")
            return self._cache[cache_key]

        try:
            # Embed the search query
            embed_response = self.client.embeddings.create(
                input=[query], model=EMBEDDING_MODEL
            )
            query_embedding = embed_response.data[0].embedding

            # Build ChromaDB where filter
            chroma_where = self._build_where_filter(filters)

            # Request more than k so keyword re-ranking has room to work
            collection_size = self.collection.count()
            if collection_size == 0:
                logger.warning("ChromaDB collection is empty — has ingestion been run?")
                return []
            n_results = min(MAX_K * 2, collection_size)

            query_kwargs: dict = {
                "query_embeddings": [query_embedding],
                "n_results": n_results,
                "include": ["metadatas", "distances"],
            }
            if chroma_where is not None:
                query_kwargs["where"] = chroma_where

            raw = self.collection.query(**query_kwargs)

            # ChromaDB returns nested lists for batch queries — always index [0]
            ids = raw["ids"][0]
            distances = raw["distances"][0]
            metadatas = raw["metadatas"][0]

            # Keyword re-ranking
            query_words = set(query.lower().split()) - STOP_WORDS

            results = []
            for chunk_id, distance, meta in zip(ids, distances, metadatas):
                chunk_keywords_str = meta.get("keywords", "").lower()
                chunk_keyword_set = {
                    kw.strip() for kw in chunk_keywords_str.split(",") if kw.strip()
                }

                matched = [
                    w for w in query_words
                    if any(w in kw for kw in chunk_keyword_set)
                ]
                keyword_match_ratio = len(matched) / max(len(query_words), 1)

                vector_score = max(0.0, 1.0 - distance)  # cosine distance → similarity
                final_score = vector_score * VECTOR_WEIGHT + keyword_match_ratio * KEYWORD_WEIGHT

                results.append({
                    "chunk_id": chunk_id,
                    "chunk_summary": meta.get("chunk_summary", ""),
                    "score": round(final_score, 4),
                    "matched_keywords": matched,
                    "page": meta.get("page", 0),
                    "section": meta.get("section", ""),
                    "company": meta.get("company", ""),
                    "year": meta.get("year", ""),
                    "doc_type": meta.get("doc_type", ""),
                })

            results.sort(key=lambda x: x["score"], reverse=True)
            results = results[:k]

            self._cache[cache_key] = results
            return results

        except Exception as e:
            logger.error(f"search_financial_docs failed: {e}", exc_info=True)
            return []

    def _build_where_filter(self, filters: dict | None) -> dict | None:
        """
        Converts a filters dict to a ChromaDB-compatible where clause.

        - 0 filters → None  (do not pass where= at all)
        - 1 filter  → {"field": {"$eq": val}}
        - 2+ filters → {"$and": [{"field": {"$eq": val}}, ...]}
        """
        allowed = {"company", "year", "doc_type"}
        active = {
            k: str(v) for k, v in (filters or {}).items()
            if k in allowed and v
        }

        if not active:
            return None
        if len(active) == 1:
            field, val = next(iter(active.items()))
            return {field: {"$eq": val}}
        return {"$and": [{field: {"$eq": val}} for field, val in active.items()]}

    # ------------------------------------------------------------------
    # Tool 2: fetch_chunk_text
    # ------------------------------------------------------------------

    def fetch_chunk_text(self, chunk_id: str) -> dict:
        """
        Fetches the full raw chunk_text from ChromaDB by chunk_id.

        Returns:
          {chunk_id, chunk_text, chunk_summary, page, section}
        or on failure:
          {error, chunk_id}
        """
        try:
            result = self.collection.get(
                ids=[chunk_id],
                include=["documents", "metadatas"],
            )

            if not result["ids"] or len(result["ids"]) == 0:
                return {"error": "chunk not found", "chunk_id": chunk_id}

            chunk_text = result["documents"][0]
            meta = result["metadatas"][0]

            return {
                "chunk_id": chunk_id,
                "chunk_text": chunk_text,
                "chunk_summary": meta.get("chunk_summary", ""),
                "page": meta.get("page", 0),
                "section": meta.get("section", ""),
            }

        except Exception as e:
            logger.error(f"fetch_chunk_text failed for {chunk_id!r}: {e}")
            return {"error": str(e), "chunk_id": chunk_id}

    # ------------------------------------------------------------------
    # Tool 3: extract_number
    # ------------------------------------------------------------------

    def extract_number(self, chunk_text: str, field_name: str) -> dict:
        """
        Extracts a specific numeric value from chunk_text.

        Steps:
        1. Regex scan for all number candidates
        2. If 1 match → return directly
        3. If 2+ matches → GPT-4o picks the best one for field_name
        4. Normalize units (B→billion, M→million, K→thousand)

        Returns:
          {value: float, unit: str, raw_string: str, field_name: str}
        or:
          {error: str, field_name: str}
        """
        try:
            candidates = NUMBER_PATTERN.findall(chunk_text)

            if not candidates:
                return {"error": "no number found", "field_name": field_name}

            if len(candidates) == 1:
                num_str, unit = candidates[0]
                return self._build_number_result(num_str, unit, field_name)

            # Multiple candidates — ask GPT-4o to disambiguate
            numbered = "\n".join(
                f"{i + 1}. {c[0]} {c[1]}".strip() for i, c in enumerate(candidates)
            )
            prompt = (
                f"From the following extracted numbers, pick the one that best "
                f"represents '{field_name}'.\n"
                f"Respond with ONLY the number (e.g., 1, 2, 3).\n\n"
                f"Candidates:\n{numbered}\n\n"
                f"Context:\n{chunk_text[:500]}"
            )
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
            )
            choice_str = response.choices[0].message.content.strip()

            try:
                idx = int(choice_str) - 1
                if idx < 0 or idx >= len(candidates):
                    idx = 0
            except ValueError:
                idx = 0

            num_str, unit = candidates[idx]
            return self._build_number_result(num_str, unit, field_name)

        except Exception as e:
            logger.error(f"extract_number failed: {e}")
            return {"error": str(e), "field_name": field_name}

    def _build_number_result(self, num_str: str, unit: str, field_name: str) -> dict:
        """Parses and normalizes a single number candidate."""
        value = float(num_str.replace(",", ""))
        unit_normalized = UNIT_MAP.get(unit.lower(), unit.lower())
        raw_string = f"{num_str} {unit}".strip()
        return {
            "value": value,
            "unit": unit_normalized,
            "raw_string": raw_string,
            "field_name": field_name,
        }

    # ------------------------------------------------------------------
    # Tool 4: calculate
    # ------------------------------------------------------------------

    def calculate(self, expression: str) -> dict:
        """
        Safe arithmetic evaluator. Uses simpleeval — NEVER uses eval().

        First validates the expression with a whitelist regex.
        Catches division by zero, invalid expressions, and syntax errors.

        Returns:
          {result: float, formula: str, expression: str}
        or:
          {error: str, expression: str}
        """
        expr = expression.strip()

        if not SAFE_EXPR_PATTERN.match(expr):
            return {
                "error": (
                    "Unsafe expression rejected — only numbers and "
                    "operators (+, -, *, /, (, ), %) are allowed."
                ),
                "expression": expression,
            }

        try:
            result = simple_eval(expr)
            return {
                "result": float(result),
                "formula": expr,
                "expression": expression,
            }
        except ZeroDivisionError:
            return {"error": "Division by zero", "expression": expression}
        except (InvalidExpression, SyntaxError) as e:
            return {"error": str(e), "expression": expression}
        except Exception as e:
            return {"error": str(e), "expression": expression}


# ---------------------------------------------------------------------------
# Tool JSON schemas for OpenAI function calling
# ---------------------------------------------------------------------------


def build_tool_schemas() -> list:
    """
    Returns the 4 OpenAI function-calling tool schemas.
    Passed to client.chat.completions.create(tools=...).
    """
    return [
        {
            "type": "function",
            "function": {
                "name": "search_financial_docs",
                "description": (
                    "Hybrid vector + keyword search over the financial document store. "
                    "Returns chunk summaries and metadata — NOT full chunk text. "
                    "Use this first to discover relevant chunks. "
                    "Call fetch_chunk_text only when exact numbers or wording are needed."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural language search query",
                        },
                        "filters": {
                            "type": "object",
                            "description": (
                                "Optional metadata filters. "
                                "Keys: company (str, e.g. 'AAPL'), "
                                "year (str, e.g. '2022'), "
                                "doc_type (str, e.g. '10K')"
                            ),
                            "properties": {
                                "company": {"type": "string"},
                                "year": {"type": "string"},
                                "doc_type": {"type": "string"},
                            },
                            "additionalProperties": False,
                        },
                        "k": {
                            "type": "integer",
                            "description": "Number of results to return (1–8, default 5)",
                            "default": 5,
                        },
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "fetch_chunk_text",
                "description": (
                    "Fetches the full raw text of a specific chunk by its chunk_id. "
                    "Use ONLY after search_financial_docs identifies a relevant chunk "
                    "and you need exact numbers or wording from it."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chunk_id": {
                            "type": "string",
                            "description": "The chunk_id, e.g. AAPL_10K_2022_chunk_0003",
                        },
                    },
                    "required": ["chunk_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "extract_number",
                "description": (
                    "Extracts a specific numeric value from a chunk of text. "
                    "Useful when a chunk contains multiple numbers and you need "
                    "one specific metric (e.g., 'total revenue', 'net income')."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chunk_text": {
                            "type": "string",
                            "description": "The raw chunk text to extract from",
                        },
                        "field_name": {
                            "type": "string",
                            "description": (
                                "The financial metric name to extract, "
                                "e.g. 'total revenue', 'net income', 'EPS'"
                            ),
                        },
                    },
                    "required": ["chunk_text", "field_name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calculate",
                "description": (
                    "Safe arithmetic evaluator for financial calculations. "
                    "Supports: +, -, *, /, (, ), %. "
                    "Use this for percentage change, ratios, growth rates, and sums. "
                    "Example: '(394.3 - 365.8) / 365.8 * 100' for YoY growth."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": (
                                "Arithmetic expression using only numbers and operators. "
                                "Example: '(394.3 - 365.8) / 365.8 * 100'"
                            ),
                        },
                    },
                    "required": ["expression"],
                },
            },
        },
    ]
