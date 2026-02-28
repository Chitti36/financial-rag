"""
chunker.py — Phase 1 Ingestion

Smart chunker: Markdown text → list of chunk dicts (500–800 tokens each).

Rules:
- Tables are atomic — never split across chunks.
- If a table exceeds 800 tokens, it becomes its own chunk with table_truncated=True.
- Text blocks use greedy accumulation with sentence-boundary splitting.
- Each chunk gets a 1-sentence LLM summary via GPT-4o.
"""

import logging
import re
from pathlib import Path
from typing import Optional

import tiktoken
from openai import OpenAI

logger = logging.getLogger(__name__)

ENCODING = tiktoken.get_encoding("cl100k_base")
TARGET_MIN_TOKENS = 500
TARGET_MAX_TOKENS = 800


class Chunker:
    def __init__(self, openai_client: OpenAI):
        self.client = openai_client
        self.enc = ENCODING

    def chunk_markdown(self, markdown_text: str, doc_stem: str) -> list:
        """
        Main entry point.
        Returns list of chunk dicts, each with:
          chunk_id, chunk_text, chunk_summary, has_table,
          table_truncated, section, page, token_count
        """
        blocks = self._parse_blocks(markdown_text)
        raw_chunks = self._build_chunks(blocks)
        raw_chunks = self._assign_chunk_ids(raw_chunks, doc_stem)

        logger.info(f"Generating summaries for {len(raw_chunks)} chunks...")
        for chunk in raw_chunks:
            chunk["chunk_summary"] = self._generate_chunk_summary(chunk["chunk_text"])

        return raw_chunks

    def _parse_blocks(self, markdown_text: str) -> list:
        """
        Splits markdown into a flat list of block dicts:
          {"type": "text"|"table"|"heading", "content": str, "tokens": int}

        Table blocks include any immediately following '> Table Summary:' blockquote.
        """
        lines = markdown_text.split("\n")
        blocks = []
        i = 0

        while i < len(lines):
            line = lines[i]

            # Heading line
            if re.match(r"^#{1,6}\s", line):
                blocks.append({
                    "type": "heading",
                    "content": line,
                    "tokens": self._count_tokens(line),
                })
                i += 1
                continue

            # Table block: contiguous lines starting with '|'
            if line.strip().startswith("|"):
                table_lines = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    table_lines.append(lines[i])
                    i += 1
                # Absorb trailing '> Table Summary:' blockquote
                while i < len(lines) and lines[i].strip().startswith("> Table Summary:"):
                    table_lines.append(lines[i])
                    i += 1
                # Also absorb '> [Chart/Image...]' blockquote immediately after a table
                while i < len(lines) and lines[i].strip().startswith("> [Chart"):
                    table_lines.append(lines[i])
                    i += 1
                content = "\n".join(table_lines)
                blocks.append({
                    "type": "table",
                    "content": content,
                    "tokens": self._count_tokens(content),
                })
                continue

            # Standalone image/chart blockquote (not after a table)
            if line.strip().startswith("> [Chart") or line.strip().startswith("> Table Summary"):
                content = line
                i += 1
                blocks.append({
                    "type": "text",
                    "content": content,
                    "tokens": self._count_tokens(content),
                })
                continue

            # Text block: accumulate until next heading or table
            text_lines = []
            while i < len(lines):
                l = lines[i]
                if re.match(r"^#{1,6}\s", l):
                    break
                if l.strip().startswith("|"):
                    break
                if l.strip().startswith("> Table Summary:") or l.strip().startswith("> [Chart"):
                    break
                text_lines.append(l)
                i += 1

            content = "\n".join(text_lines).strip()
            if content:
                blocks.append({
                    "type": "text",
                    "content": content,
                    "tokens": self._count_tokens(content),
                })

        return blocks

    def _count_tokens(self, text: str) -> int:
        return len(self.enc.encode(text))

    def _build_chunks(self, blocks: list) -> list:
        """
        Greedy accumulation algorithm.
        - Text fills a buffer until it reaches 500–800 tokens, then flushes.
        - Tables always flush the current buffer first, then become their own chunk.
        Tracks current_section and current_page from heading blocks.
        """
        chunks = []
        buffer = []
        buffer_tokens = 0
        current_section = "document_start"
        current_page = 0
        buffer_has_table = False
        buffer_table_truncated = False

        def flush():
            nonlocal buffer, buffer_tokens, buffer_has_table, buffer_table_truncated
            if not buffer:
                return
            chunk = self._flush_buffer(
                buffer, current_section, current_page,
                buffer_has_table, buffer_table_truncated
            )
            chunks.append(chunk)
            buffer = []
            buffer_tokens = 0
            buffer_has_table = False
            buffer_table_truncated = False

        for block in blocks:
            btype = block["type"]
            bcontent = block["content"]
            btokens = block["tokens"]

            if btype == "heading":
                # Update state from headings
                page_match = re.search(r"^## Page (\d+)", bcontent)
                if page_match:
                    current_page = int(page_match.group(1))
                else:
                    # Any other heading → update section
                    heading_text = re.sub(r"^#{1,6}\s+", "", bcontent).strip()
                    if heading_text and heading_text != bcontent.split()[0]:
                        current_section = heading_text
                    elif heading_text:
                        current_section = heading_text
                continue

            if btype == "table":
                # Flush current text buffer before table
                flush()
                # Table is its own chunk
                truncated = btokens > TARGET_MAX_TOKENS
                chunk = self._flush_buffer(
                    [block], current_section, current_page,
                    has_table=True, table_truncated=truncated
                )
                chunks.append(chunk)
                continue

            # Text block
            if buffer_tokens + btokens <= TARGET_MAX_TOKENS:
                buffer.append(block)
                buffer_tokens += btokens
            elif buffer_tokens >= TARGET_MIN_TOKENS:
                # Buffer is full enough — flush and start fresh
                flush()
                buffer.append(block)
                buffer_tokens = btokens
            else:
                # Buffer not big enough to flush alone — try to split at sentence boundary
                remaining_capacity = TARGET_MAX_TOKENS - buffer_tokens
                first_part, remainder = self._split_text_at_sentences(bcontent, remaining_capacity)

                if first_part:
                    buffer.append({
                        "type": "text",
                        "content": first_part,
                        "tokens": self._count_tokens(first_part),
                    })
                    buffer_tokens += self._count_tokens(first_part)
                    flush()

                if remainder:
                    remainder_block = {
                        "type": "text",
                        "content": remainder,
                        "tokens": self._count_tokens(remainder),
                    }
                    buffer.append(remainder_block)
                    buffer_tokens += remainder_block["tokens"]
                elif not first_part:
                    buffer.append(block)
                    buffer_tokens += btokens

        flush()
        return chunks

    def _flush_buffer(
        self,
        buffer: list,
        section: str,
        page: int,
        has_table: bool,
        table_truncated: bool,
    ) -> dict:
        """
        Joins buffer block contents and returns a raw chunk dict
        (chunk_summary is an empty placeholder, filled later).
        """
        text = "\n\n".join(b["content"] for b in buffer if b["content"].strip())
        return {
            "chunk_id": "",  # filled by _assign_chunk_ids
            "chunk_text": text,
            "chunk_summary": "",  # filled after
            "has_table": has_table,
            "table_truncated": table_truncated,
            "section": section,
            "page": page,
            "token_count": self._count_tokens(text),
        }

    def _split_text_at_sentences(self, text: str, max_tokens: int) -> tuple:
        """
        Splits text at sentence boundaries ('. ', '? ', '! ') such that
        the first part fits within max_tokens.
        Falls back to word boundary split if no sentence boundary found.
        Returns (first_part, remainder).
        """
        sentences = re.split(r"(?<=[.?!])\s+", text)
        first_parts = []
        current_tokens = 0

        for sentence in sentences:
            s_tokens = self._count_tokens(sentence)
            if current_tokens + s_tokens <= max_tokens:
                first_parts.append(sentence)
                current_tokens += s_tokens
            else:
                break

        if not first_parts:
            # Fallback: hard word-boundary split
            words = text.split()
            first_words = []
            current_tokens = 0
            for word in words:
                w_tokens = self._count_tokens(word + " ")
                if current_tokens + w_tokens <= max_tokens:
                    first_words.append(word)
                    current_tokens += w_tokens
                else:
                    break
            first_part = " ".join(first_words)
            remainder = text[len(first_part):].strip()
            return first_part, remainder

        first_part = " ".join(first_parts)
        remainder = text[len(first_part):].strip()
        return first_part, remainder

    def _generate_chunk_summary(self, chunk_text: str) -> str:
        """
        Calls GPT-4o to generate a 1-sentence summary for the chunk.
        Returns empty string on failure.
        """
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "In one sentence, summarize the key financial information in this passage. "
                            "Be specific about numbers and entities mentioned.\n\n"
                            f"{chunk_text[:2000]}"
                        ),
                    }
                ],
                max_tokens=100,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.warning(f"Chunk summary generation failed: {e}")
            return ""

    def _assign_chunk_ids(self, chunks: list, doc_stem: str) -> list:
        """
        Assigns chunk_id as '{doc_stem}_chunk_{n:04d}' (zero-indexed).
        """
        for n, chunk in enumerate(chunks):
            chunk["chunk_id"] = f"{doc_stem}_chunk_{n:04d}"
        return chunks
