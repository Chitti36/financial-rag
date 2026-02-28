"""
main.py — Financial Document RAG System
Top-level entry point.

Runs the full pipeline:
    Query → FinancialAgent (Phase 2) → TrustLayer (Phase 3) → ResponseFormatter (Phase 4)

Usage:
    python main.py --query "What was Apple's revenue in FY2022?"
    python main.py --query "Compare Apple and Microsoft net income" --company AAPL --year 2022
    python main.py --query "..." --json          # machine-readable output
    python main.py --query "..." --no-trust      # skip trust layer (faster)
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# Allow imports from project root when running as a script
sys.path.insert(0, str(Path(__file__).parent))

from src.inference.agent import FinancialAgent, MaxIterationsError
from src.inference.formatter import ResponseFormatter
from src.inference.tools import FinancialTools
from src.inference.trust import TrustLayer


def build_filters(args: argparse.Namespace) -> dict | None:
    """Builds a filters dict from CLI args. Returns None when no filters are set."""
    filters = {}
    if args.company:
        filters["company"] = args.company.upper()
    if args.year:
        filters["year"] = str(args.year)
    if args.doc_type:
        filters["doc_type"] = args.doc_type.upper()
    return filters if filters else None


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Financial Document RAG — query SEC filings with trust verification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --query "What was Apple's revenue in FY2022?"
  python main.py --query "Net income trend?" --company AAPL --year 2022 --doc_type 10K
  python main.py --query "..." --json
  python main.py --query "..." --no-trust
        """,
    )
    parser.add_argument("--query", required=True, help="Natural language question")
    parser.add_argument("--company", default=None, help="Filter: company ticker (e.g. AAPL)")
    parser.add_argument("--year", default=None, help="Filter: fiscal year (e.g. 2022)")
    parser.add_argument("--doc_type", default=None, help="Filter: 10K, 10Q, EARNINGS, 8K")
    parser.add_argument(
        "--max_iterations",
        type=int,
        default=10,
        help="Max ReAct iterations (default 10)",
    )
    parser.add_argument(
        "--no-trust",
        action="store_true",
        help="Skip the Trust Layer (faster, no verification)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output machine-readable JSON instead of formatted text",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    # Logging
    log_level = logging.DEBUG if args.verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # API key check
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY is not set.", file=sys.stderr)
        print("       Copy .env.example to .env and fill in your key.", file=sys.stderr)
        sys.exit(1)

    # Vectorstore check
    base_dir = Path(__file__).parent
    chroma_dir = base_dir / "vectorstore"
    if not chroma_dir.exists():
        print(
            f"ERROR: vectorstore not found at '{chroma_dir}'.\n"
            "       Ingest PDFs first:\n"
            "           python src/ingestion/run.py --input data/raw_pdfs/",
            file=sys.stderr,
        )
        sys.exit(1)

    # Set up components
    client = OpenAI(api_key=api_key)
    filters = build_filters(args)
    agent = FinancialAgent(client, chroma_dir, max_iterations=args.max_iterations)
    formatter = ResponseFormatter()

    # Print query header (suppressed in JSON mode)
    if not args.json_output:
        print(f"\nQuery: {args.query}")
        if filters:
            print(f"Filters: {filters}")
        print("=" * 60)

    # Phase 2: Run the ReAct agent
    try:
        agent_result = agent.run(args.query, filters=filters)
    except MaxIterationsError as e:
        if args.json_output:
            print(json.dumps({"error": str(e)}, indent=2))
        else:
            print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)

    # Phase 3: Trust Layer (optional)
    if args.no_trust:
        if args.json_output:
            print(json.dumps({
                "answer": agent_result.answer,
                "trust_layer": "skipped",
                "chunks_retrieved": len(agent_result.chunks_used),
            }, indent=2))
        else:
            print("\nANSWER (unverified):")
            print(agent_result.answer)
            print(f"\n[Sources: {len(agent_result.chunks_used)} chunk(s) retrieved]")
        return

    tools = FinancialTools(client, chroma_dir)
    trust = TrustLayer(client, tools)
    trust_result = trust.verify(agent_result)

    # Phase 4: Format output
    if args.json_output:
        print(json.dumps(formatter.format_json(trust_result), indent=2))
    else:
        print()
        print(formatter.format(trust_result))
        print()


if __name__ == "__main__":
    main()
