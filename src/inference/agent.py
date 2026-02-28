"""
agent.py — Phase 2 Inference

ReAct agent using OpenAI tool calling API.
Implements a Think → Act → Observe loop with a configurable iteration limit.

Usage:
    python src/inference/agent.py --query "What was Apple's revenue in 2022?" \\
        [--company AAPL] [--year 2022] [--doc_type 10K]
"""

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.inference.tools import FinancialTools, build_tool_schemas

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 10
TOKEN_BUDGET_CHARS = 12000  # ~3000 tokens at 4 chars/token


@dataclass
class AgentResult:
    """Structured result from FinancialAgent.run(), used by TrustLayer."""
    answer: str
    query: str
    chunks_used: list = field(default_factory=list)
    filters: dict | None = None


class MaxIterationsError(Exception):
    """Raised when the ReAct loop exceeds the maximum iteration limit."""
    pass


SYSTEM_PROMPT = """You are a financial document analyst with access to a ChromaDB vectorstore \
containing SEC filings and financial reports (10-K, 10-Q, 8-K, EARNINGS).

## Available Tools
1. search_financial_docs(query, filters, k=5)
   - Hybrid search returning chunk SUMMARIES and metadata only — NOT full text.
   - Always call this first to locate relevant chunks.
   - filters: optional dict with keys: company (str), year (str), doc_type (str)
   - k: max results (1–8)

2. fetch_chunk_text(chunk_id)
   - Fetches the full raw text of a specific chunk.
   - Call this ONLY when you need exact numbers or wording from a chunk.

3. extract_number(chunk_text, field_name)
   - Extracts a specific numeric value from text when multiple numbers are present.

4. calculate(expression)
   - Safe arithmetic: +, -, *, /, (, ), %
   - Use for percentage change, growth rates, ratios, and sums.

## Token Budget Rules (IMPORTANT)
- Do NOT paste full chunk_text into your reasoning unless you fetched it with fetch_chunk_text.
- Summarize tool results concisely — include chunk_id, score, and key facts only.
- Keep reasoning to under 3000 tokens per turn.

## Reasoning Strategy
1. Think: what data do you need?
2. Search with search_financial_docs (use filters when you know company/year/doc_type).
3. If you need exact numbers, call fetch_chunk_text for the most relevant chunk_id.
4. If math is needed, call calculate.
5. When you have sufficient data, give your final answer. Do NOT call more tools.

## Financial Domain Notes
- Monetary values may be in millions, billions, or thousands — always include units.
- Common metrics: revenue, net income, EPS, gross margin, operating income, free cash flow,
  total assets, total liabilities, shareholders equity, cash and equivalents.
- Always cite: company, document year, doc_type, and page number in your final answer.
- If data is not found, say so clearly — do not guess or hallucinate numbers.
"""


class FinancialAgent:
    def __init__(
        self,
        openai_client: OpenAI,
        chroma_persist_dir: Path,
        max_iterations: int = MAX_ITERATIONS,
    ):
        self.client = openai_client
        self.tools = FinancialTools(openai_client, chroma_persist_dir)
        self.max_iterations = max_iterations
        self.tool_schemas = build_tool_schemas()

        # Safe dict-based dispatch — no getattr on arbitrary strings
        self._tool_dispatch = {
            "search_financial_docs": self.tools.search_financial_docs,
            "fetch_chunk_text": self.tools.fetch_chunk_text,
            "extract_number": self.tools.extract_number,
            "calculate": self.tools.calculate,
        }

    def _extract_chunks_from_messages(self, messages: list) -> list:
        """
        Scans message history for tool results from search_financial_docs.
        Returns deduplicated list of chunk dicts (highest score wins per chunk_id).
        Safely skips: fetch_chunk_text dicts, calculate dicts, trim-summary dicts.
        """
        seen: dict = {}  # chunk_id -> chunk_dict
        for msg in messages:
            if msg.get("role") != "tool":
                continue
            try:
                parsed = json.loads(msg.get("content", "{}"))
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(parsed, list):
                continue  # skip fetch/calculate/trim results (they're dicts)
            for item in parsed:
                if not isinstance(item, dict) or not item.get("chunk_id"):
                    continue
                cid = item["chunk_id"]
                if item.get("score", 0) >= seen.get(cid, {}).get("score", -1):
                    seen[cid] = item
        return list(seen.values())

    def run(self, query: str, filters: dict | None = None) -> "AgentResult":
        """
        Runs the ReAct loop for a given query.

        Returns AgentResult with the answer, original query, and chunks retrieved.
        Raises MaxIterationsError if the loop exceeds self.max_iterations.
        """
        # Build initial message history
        user_content = query
        if filters:
            filter_hint = ", ".join(f"{k}={v}" for k, v in filters.items())
            user_content += f"\n\n[Available filters applied: {filter_hint}]"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        logger.info(f"Starting ReAct loop | query: {query!r} | filters: {filters}")

        for iteration in range(1, self.max_iterations + 1):
            logger.info(f"[Iteration {iteration}/{self.max_iterations}] Calling GPT-4o...")

            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                tools=self.tool_schemas,
                tool_choice="auto",
            )
            message = response.choices[0].message

            # Log thinking
            if message.content:
                logger.info(f"[Think] {message.content[:300]}")

            # Serialize and append assistant message
            assistant_msg: dict = {"role": "assistant", "content": message.content}
            if message.tool_calls:
                assistant_msg["tool_calls"] = [
                    tc.model_dump() for tc in message.tool_calls
                ]
            messages.append(assistant_msg)

            # No tool calls → final answer
            if not message.tool_calls:
                final_answer = message.content or "No answer generated."
                logger.info(f"[Final Answer] {final_answer[:400]}")
                chunks = self._extract_chunks_from_messages(messages)
                return AgentResult(
                    answer=final_answer,
                    query=query,
                    chunks_used=chunks,
                    filters=filters,
                )

            # Execute each tool call
            for tool_call in message.tool_calls:
                tool_name = tool_call.function.name
                tool_args_str = tool_call.function.arguments
                logger.info(f"[Act] {tool_name}({tool_args_str[:200]})")

                try:
                    tool_args = json.loads(tool_args_str)
                    tool_fn = self._tool_dispatch.get(tool_name)
                    if tool_fn is None:
                        tool_result = {"error": f"unknown tool: {tool_name!r}"}
                    else:
                        tool_result = tool_fn(**tool_args)
                except json.JSONDecodeError as e:
                    tool_result = {"error": f"invalid JSON args: {e}", "tool": tool_name}
                except TypeError as e:
                    tool_result = {"error": f"invalid tool args: {e}", "tool": tool_name}
                except Exception as e:
                    tool_result = {"error": str(e), "tool": tool_name}

                tool_result_str = json.dumps(tool_result, default=str)
                logger.info(f"[Observe] {tool_name} → {tool_result_str[:400]}")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result_str,
                })

            # Token budget check — trim if messages are growing too large
            total_chars = sum(len(str(m.get("content", ""))) for m in messages)
            if total_chars > TOKEN_BUDGET_CHARS:
                logger.warning(
                    f"Context size ~{total_chars} chars — trimming older messages."
                )
                self._trim_messages(messages)

        raise MaxIterationsError(
            f"Agent did not reach a final answer within {self.max_iterations} iterations."
        )

    def _trim_messages(self, messages: list) -> None:
        """
        Trims the message history to stay within token budget.
        Preserves: system (index 0), user (index 1), last 6 messages.
        Mutates messages in place.
        """
        if len(messages) <= 8:
            return

        preserved_start = messages[:2]   # system + user
        preserved_end = messages[-6:]    # most recent 6

        trimmed_count = len(messages) - 8
        summary_msg = {
            "role": "tool",
            "tool_call_id": "trim_summary",
            "content": json.dumps({
                "note": (
                    f"[{trimmed_count} earlier tool result messages were trimmed "
                    "to stay within the token budget. Key facts should be in recent messages.]"
                )
            }),
        }

        messages.clear()
        messages.extend(preserved_start + [summary_msg] + preserved_end)

    @staticmethod
    def _parse_filters(args: argparse.Namespace) -> dict | None:
        """Builds a filters dict from argparse args. Returns None if no filters set."""
        filters = {}
        if getattr(args, "company", None):
            filters["company"] = args.company
        if getattr(args, "year", None):
            filters["year"] = args.year
        if getattr(args, "doc_type", None):
            filters["doc_type"] = args.doc_type
        return filters if filters else None


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Financial RAG Agent — Phase 2 Inference"
    )
    parser.add_argument("--query", required=True, help="Question to answer")
    parser.add_argument("--company", default=None, help="Filter by company ticker, e.g. AAPL")
    parser.add_argument("--year", default=None, help="Filter by year, e.g. 2022")
    parser.add_argument("--doc_type", default=None, help="Filter by doc type, e.g. 10K")
    parser.add_argument(
        "--max_iterations",
        type=int,
        default=MAX_ITERATIONS,
        help=f"Max ReAct iterations (default {MAX_ITERATIONS})",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable not set.")
        print("       Copy .env.example to .env and add your key.")
        sys.exit(1)

    base_dir = Path(__file__).parent.parent.parent
    chroma_dir = base_dir / "vectorstore"

    if not chroma_dir.exists():
        print(
            f"ERROR: vectorstore not found at {chroma_dir}\n"
            "       Run ingestion first: python src/ingestion/run.py --input data/raw_pdfs/"
        )
        sys.exit(1)

    client = OpenAI(api_key=api_key)
    agent = FinancialAgent(client, chroma_dir, max_iterations=args.max_iterations)
    filters = FinancialAgent._parse_filters(args)

    print(f"\nQuery: {args.query}")
    if filters:
        print(f"Filters: {filters}")
    print("=" * 60)

    try:
        result = agent.run(args.query, filters=filters)
        print("\nANSWER:")
        print(result.answer)
        print(f"\n[Sources: {len(result.chunks_used)} chunk(s) retrieved]")
        print("=" * 60)
    except MaxIterationsError as e:
        print(f"\nERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
