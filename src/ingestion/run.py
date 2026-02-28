"""
run.py — Phase 1 Ingestion Orchestrator

CLI entry point for the offline ingestion pipeline.
Processes PDFs end-to-end: PDF → Markdown → Chunks → ChromaDB.

Usage:
    python src/ingestion/run.py --input data/raw_pdfs/
    python src/ingestion/run.py --input data/raw_pdfs/ --test
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.ingestion.pdf_converter import PDFConverter
from src.ingestion.chunker import Chunker
from src.ingestion.metadata import MetadataExtractor
from src.ingestion.embedder import Embedder

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Financial Document RAG — Phase 1 Ingestion Pipeline"
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to directory containing PDF files",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Process only the first PDF found (test mode)",
    )
    return parser.parse_args()


def setup_logging() -> None:
    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def ensure_directories(base_dir: Path) -> dict:
    """
    Creates all required directories under base_dir.
    Returns a dict of named Path objects.
    """
    dirs = {
        "raw_pdfs": base_dir / "data" / "raw_pdfs",
        "markdown": base_dir / "data" / "markdown",
        "chunks": base_dir / "data" / "chunks",
        "vectorstore": base_dir / "vectorstore",
    }
    for name, path in dirs.items():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def process_document(
    pdf_path: Path,
    dirs: dict,
    converter: PDFConverter,
    chunker: Chunker,
    extractor: MetadataExtractor,
    embedder: Embedder,
) -> dict:
    """
    Processes a single PDF through the full ingestion pipeline.

    Steps:
      1. PDF → Markdown
      2. Markdown → Chunks
      3. Metadata extraction + enrichment
      4. Save chunks JSON (crash-recovery checkpoint)
      5. Embed + store in ChromaDB

    Returns a summary dict: {file, chunks, status}
    """
    stem = pdf_path.stem

    try:
        # Step 1: PDF → Markdown
        print(f"\n[1/4] Converting {pdf_path.name} to Markdown...")
        markdown_path = converter.convert(pdf_path)
        markdown_text = markdown_path.read_text(encoding="utf-8")
        print(f"      → {markdown_path.name} ({len(markdown_text):,} chars)")

        # Step 2: Chunk markdown
        print(f"[2/4] Chunking {pdf_path.name}...")
        chunks = chunker.chunk_markdown(markdown_text, stem)
        print(f"      → {len(chunks)} chunks produced")

        # Step 3: Metadata extraction + enrichment
        print(f"[3/4] Extracting metadata for {pdf_path.name}...")
        file_meta = extractor.parse_filename(pdf_path)
        print(
            f"      → company={file_meta['company']}, "
            f"doc_type={file_meta['doc_type']}, year={file_meta['year']}"
        )
        doc_summary = extractor.generate_doc_summary(markdown_text, file_meta)
        chunks = extractor.enrich_chunks(chunks, file_meta, doc_summary)

        # Step 4: Save chunks JSON checkpoint
        chunks_path = dirs["chunks"] / f"{stem}.json"
        chunks_path.write_text(
            json.dumps(chunks, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"      → Saved {chunks_path.name}")

        # Step 5: Embed + store
        print(f"[4/4] Embedding and storing {pdf_path.name}...")
        count = embedder.embed_and_store(chunks)
        print(f"      → Stored {count}/{len(chunks)} chunks in ChromaDB")

        return {"file": pdf_path.name, "chunks": count, "status": "success"}

    except Exception as e:
        logger.error(f"Failed to process {pdf_path.name}: {e}", exc_info=True)
        return {"file": pdf_path.name, "chunks": 0, "status": f"error: {e}"}


def main() -> None:
    load_dotenv()
    setup_logging()
    args = parse_args()

    # Validate input directory
    input_dir = args.input.resolve()
    if not input_dir.is_dir():
        print(f"ERROR: --input path does not exist or is not a directory: {input_dir}")
        sys.exit(1)

    pdf_files = sorted(input_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"ERROR: No PDF files found in {input_dir}")
        sys.exit(1)

    # Determine project root (two levels up from this file: src/ingestion/run.py)
    base_dir = Path(__file__).parent.parent.parent
    dirs = ensure_directories(base_dir)

    if args.test:
        print("[TEST MODE] Processing only 1 document.")
        pdf_files = pdf_files[:1]

    # Validate API key
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable not set.")
        print("       Copy .env.example to .env and add your key.")
        sys.exit(1)

    # Check for duplicate stems (would cause chunk_id collisions)
    stems = [p.stem for p in pdf_files]
    seen = set()
    for stem in stems:
        if stem in seen:
            logger.warning(
                f"Duplicate filename stem detected: '{stem}'. "
                "This will cause chunk_id collisions in ChromaDB."
            )
        seen.add(stem)

    # Initialize shared OpenAI client and all pipeline modules
    openai_client = OpenAI(api_key=api_key)
    converter = PDFConverter(openai_client, output_dir=dirs["markdown"])
    chunker = Chunker(openai_client)
    extractor = MetadataExtractor(openai_client)
    embedder = Embedder(openai_client, chroma_persist_dir=dirs["vectorstore"])

    print(f"\nIngestion pipeline starting — {len(pdf_files)} PDF(s) to process.")
    print("=" * 60)

    results = []
    for pdf_path in pdf_files:
        print(f"\nProcessing: {pdf_path.name}")
        result = process_document(pdf_path, dirs, converter, chunker, extractor, embedder)
        results.append(result)

    # Final summary
    print("\n" + "=" * 60)
    successes = [r for r in results if r["status"] == "success"]
    failures = [r for r in results if r["status"] != "success"]
    total_chunks = sum(r["chunks"] for r in successes)

    print(f"Ingestion complete: {len(successes)} succeeded, {len(failures)} failed.")
    print(f"Total chunks stored in ChromaDB: {total_chunks}")

    if failures:
        print("\nFailed documents:")
        for r in failures:
            print(f"  ✗ {r['file']}: {r['status']}")

    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
