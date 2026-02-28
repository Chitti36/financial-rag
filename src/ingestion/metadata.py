"""
metadata.py — Phase 1 Ingestion

Enriches chunk dicts with document-level and chunk-level metadata.

Responsibilities:
- Parse filename → company, doc_type, year
- Generate one doc_summary per document (LLM call, done once)
- Extract 4-8 keywords per chunk (LLM call per chunk)
- Enrich all chunks with the above metadata
"""

import json
import logging
import re
from pathlib import Path

import tiktoken
from openai import OpenAI

logger = logging.getLogger(__name__)

ENCODING = tiktoken.get_encoding("cl100k_base")

# Mapping from normalized doc_type key → list of filename fragment patterns
DOC_TYPE_PATTERNS = {
    "10K": ["10k", "10-k", "annual"],
    "10Q": ["10q", "10-q", "quarterly"],
    "8K": ["8k", "8-k"],
    "EARNINGS": ["earnings", "er"],
    "PROXY": ["proxy", "def14a"],
}


class MetadataExtractor:
    def __init__(self, openai_client: OpenAI):
        self.client = openai_client

    def parse_filename(self, pdf_path: Path) -> dict:
        """
        Parses filename like 'AAPL_10K_2022.pdf' into structured fields.
        Expected format: {TICKER}_{DOC_TYPE}_{YEAR}.pdf

        Returns:
          {
            "company": str,   e.g. "AAPL"
            "doc_type": str,  e.g. "10K"
            "year": str,      e.g. "2022"
            "doc_stem": str   e.g. "AAPL_10K_2022"
          }

        Falls back to "UNKNOWN" for any unrecognized field. Never raises.
        """
        stem = pdf_path.stem
        parts = stem.split("_")

        company = "UNKNOWN"
        doc_type = "UNKNOWN"
        year = "UNKNOWN"

        # Find year: first part that is a 4-digit number
        year_idx = None
        for i, part in enumerate(parts):
            if re.match(r"^\d{4}$", part):
                year = part
                year_idx = i
                break

        # Find doc_type: match against DOC_TYPE_PATTERNS
        doc_type_idx = None
        for i, part in enumerate(parts):
            part_lower = part.lower()
            for key, patterns in DOC_TYPE_PATTERNS.items():
                if any(p in part_lower for p in patterns):
                    doc_type = key
                    doc_type_idx = i
                    break
            if doc_type != "UNKNOWN":
                break

        # Company: everything before the earliest identified field
        special_indices = [i for i in [year_idx, doc_type_idx] if i is not None]
        if special_indices:
            company_end = min(special_indices)
            if company_end > 0:
                company = "_".join(parts[:company_end]).upper()
            elif len(parts) >= 3:
                # Fallback: first part is company if it looks like a ticker
                company = parts[0].upper()
        else:
            # Nothing recognized — use first part as company
            if parts:
                company = parts[0].upper()

        logger.debug(
            f"Parsed '{stem}': company={company}, doc_type={doc_type}, year={year}"
        )
        return {
            "company": company,
            "doc_type": doc_type,
            "year": year,
            "doc_stem": stem,
        }

    def generate_doc_summary(self, markdown_text: str, file_meta: dict) -> str:
        """
        Calls GPT-4o once per document to generate a 2-3 sentence summary.
        Truncates input to 3000 tokens before sending.
        """
        truncated = self._truncate_to_tokens(markdown_text, 3000)

        prompt = (
            f"You are analyzing a financial document.\n"
            f"Company: {file_meta['company']}\n"
            f"Document type: {file_meta['doc_type']}\n"
            f"Year: {file_meta['year']}\n\n"
            "In 2-3 sentences, summarize the key financial highlights, "
            "risks, or disclosures in this document. Be specific about "
            "numbers or major events if present.\n\n"
            f"Document excerpt:\n{truncated}"
        )

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.warning(f"Doc summary generation failed: {e}")
            return ""

    def extract_keywords(self, chunk_text: str, file_meta: dict) -> list:
        """
        Calls GPT-4o to extract 4-8 financial keywords from a chunk.
        For table-heavy chunks (>30% pipe chars), uses chunk_text as-is
        since the summary is embedded in the Table Summary blockquote.

        Returns a list of 4-8 strings.
        """
        # Detect table-heavy chunks and use the Table Summary line as input
        pipe_ratio = chunk_text.count("|") / max(len(chunk_text), 1)
        if pipe_ratio > 0.3:
            # Extract the Table Summary blockquote if present
            match = re.search(r"> Table Summary:\s*(.+)", chunk_text)
            input_text = match.group(1).strip() if match else chunk_text[:500]
        else:
            input_text = chunk_text[:1500]

        prompt = (
            "Extract 4-8 specific financial keywords or phrases from this passage. "
            "Include metric names, entity names, section names, years, and key financial concepts. "
            'Return ONLY a JSON array of strings, no explanation. Example: ["revenue", "net income", "Apple", "2022"]\n\n'
            f"Passage:\n{input_text}"
        )

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=100,
            )
            content = response.choices[0].message.content.strip()

            # Try to parse JSON array
            try:
                keywords = json.loads(content)
                if isinstance(keywords, list):
                    return [str(k).strip() for k in keywords[:8] if k]
            except json.JSONDecodeError:
                pass

            # Fallback: comma-split
            keywords = [k.strip().strip('"[]') for k in content.split(",")]
            return [k for k in keywords if k][:8]

        except Exception as e:
            logger.warning(f"Keyword extraction failed: {e}")
            # Return basic fallback keywords from file metadata
            return [file_meta["company"], file_meta["doc_type"], file_meta["year"]]

    def enrich_chunks(self, chunks: list, file_meta: dict, doc_summary: str) -> list:
        """
        Adds metadata fields to each chunk dict.
        Preserves all existing fields set by chunker.py.
        """
        for chunk in chunks:
            chunk["company"] = file_meta["company"]
            chunk["year"] = file_meta["year"]
            chunk["doc_type"] = file_meta["doc_type"]
            chunk["doc_summary"] = doc_summary
            chunk["keywords"] = self.extract_keywords(chunk["chunk_text"], file_meta)

        return chunks

    def _truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """
        Truncates text to max_tokens using cl100k_base.
        Decodes truncated token list back to string.
        """
        tokens = ENCODING.encode(text)
        if len(tokens) <= max_tokens:
            return text
        return ENCODING.decode(tokens[:max_tokens])
