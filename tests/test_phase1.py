"""
test_phase1.py — Unit and integration tests for Phase 1 Ingestion.

Unit tests use mocked OpenAI client (no live API calls).
Integration test requires OPENAI_API_KEY env var and is marked separately.

Run:
    pytest tests/test_phase1.py -v                    # unit tests only
    pytest tests/test_phase1.py -v -m integration     # integration test
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.chunker import Chunker
from src.ingestion.embedder import Embedder
from src.ingestion.metadata import MetadataExtractor
from src.ingestion.pdf_converter import PDFConverter


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_openai():
    """Returns a mock OpenAI client with predictable responses."""
    client = MagicMock()

    # Mock chat completion for summaries and keywords
    def fake_chat_create(**kwargs):
        mock_choice = MagicMock()
        mock_choice.message.content = (
            '["revenue", "net income", "Apple", "2022"]'
            if "keyword" in str(kwargs.get("messages", "")).lower()
            else "This chunk summarizes key financial metrics for the period."
        )
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        return mock_response

    client.chat.completions.create.side_effect = fake_chat_create

    # Mock embeddings
    def fake_embed_create(**kwargs):
        texts = kwargs.get("input", [])
        mock_data = []
        for _ in texts:
            item = MagicMock()
            item.embedding = [0.1] * 1536  # text-embedding-3-small dimension
            mock_data.append(item)
        mock_response = MagicMock()
        mock_response.data = mock_data
        return mock_response

    client.embeddings.create.side_effect = fake_embed_create
    return client


@pytest.fixture
def mock_chroma(tmp_path):
    """Returns a mock ChromaDB collection."""
    collection = MagicMock()
    collection.count.return_value = 0

    chroma_client = MagicMock()
    chroma_client.get_or_create_collection.return_value = collection

    with patch("src.ingestion.embedder.chromadb.PersistentClient", return_value=chroma_client):
        yield collection


# ---------------------------------------------------------------------------
# MetadataExtractor tests
# ---------------------------------------------------------------------------


def test_filename_parsing_standard():
    """Standard format: TICKER_DOCTYPE_YEAR.pdf"""
    extractor = MetadataExtractor(MagicMock())

    result = extractor.parse_filename(Path("AAPL_10K_2022.pdf"))
    assert result["company"] == "AAPL"
    assert result["doc_type"] == "10K"
    assert result["year"] == "2022"
    assert result["doc_stem"] == "AAPL_10K_2022"


def test_filename_parsing_lowercase():
    """Lowercase doc type should still be recognized."""
    extractor = MetadataExtractor(MagicMock())

    result = extractor.parse_filename(Path("msft_10-k_2023.pdf"))
    assert result["company"] == "MSFT"
    assert result["doc_type"] == "10K"
    assert result["year"] == "2023"


def test_filename_parsing_quarterly():
    """10-Q recognition."""
    extractor = MetadataExtractor(MagicMock())
    result = extractor.parse_filename(Path("TSLA_10Q_2021.pdf"))
    assert result["doc_type"] == "10Q"


def test_filename_parsing_unparseable():
    """Unparseable filename → UNKNOWN for unrecognized fields, no exception."""
    extractor = MetadataExtractor(MagicMock())
    result = extractor.parse_filename(Path("randomfilename.pdf"))
    assert result["doc_stem"] == "randomfilename"
    # Should not raise, all fields should be strings
    assert isinstance(result["company"], str)
    assert isinstance(result["doc_type"], str)
    assert isinstance(result["year"], str)


def test_filename_parsing_earnings():
    """EARNINGS doc type."""
    extractor = MetadataExtractor(MagicMock())
    result = extractor.parse_filename(Path("AMZN_EARNINGS_2023.pdf"))
    assert result["doc_type"] == "EARNINGS"


# ---------------------------------------------------------------------------
# PDFConverter tests
# ---------------------------------------------------------------------------


def test_table_markdown_rendering():
    """_render_table_as_markdown produces valid GFM table structure."""
    converter = PDFConverter(MagicMock(), Path("/tmp"))

    table_data = [
        ["Metric", "2022", "2021"],
        ["Revenue", "$394B", "$366B"],
        ["Net Income", "$100B", "$95B"],
    ]

    result = converter._render_table_as_markdown(table_data)

    # Must have header row
    assert "| Metric | 2022 | 2021 |" in result
    # Must have separator row
    assert "| --- | --- | --- |" in result
    # Must have data rows
    assert "| Revenue | $394B | $366B |" in result
    assert "| Net Income | $100B | $95B |" in result


def test_table_markdown_rendering_none_cells():
    """None cells in pdfplumber tables become empty strings."""
    converter = PDFConverter(MagicMock(), Path("/tmp"))

    table_data = [
        ["Header", None, "Col3"],
        [None, "Value", None],
    ]
    result = converter._render_table_as_markdown(table_data)
    assert result  # Should not crash
    assert "|" in result


def test_table_markdown_rendering_empty():
    """Empty table returns empty string."""
    converter = PDFConverter(MagicMock(), Path("/tmp"))
    assert converter._render_table_as_markdown([]) == ""
    assert converter._render_table_as_markdown([[]]) == ""


# ---------------------------------------------------------------------------
# Chunker tests
# ---------------------------------------------------------------------------


def _make_long_text(approx_tokens: int) -> str:
    """Generate synthetic text of approximately the given token count."""
    word = "financial "
    words_needed = approx_tokens // 2  # rough estimate: ~2 tokens per word
    return (word * words_needed).strip()


def test_chunker_table_atomic(mock_openai):
    """A large table (>800 tokens) becomes its own chunk with table_truncated=True."""
    chunker = Chunker(mock_openai)

    # Build a large table: many rows
    rows = ["| Col A | Col B | Col C |", "| --- | --- | --- |"]
    for i in range(80):
        rows.append(f"| Financial metric {i} | Value {i} million dollars | Change {i}% |")
    large_table = "\n".join(rows)

    markdown = f"# TEST_DOC\n\n## Page 1\n\nSome intro text.\n\n{large_table}\n"
    chunks = chunker.chunk_markdown(markdown, "TEST_DOC")

    # Find the table chunk
    table_chunks = [c for c in chunks if c["has_table"]]
    assert len(table_chunks) >= 1

    # The large table should be truncated
    large_table_chunks = [c for c in table_chunks if c["table_truncated"]]
    assert len(large_table_chunks) >= 1


def test_chunker_table_small_not_truncated(mock_openai):
    """A small table (<=800 tokens) has table_truncated=False."""
    chunker = Chunker(mock_openai)

    small_table = (
        "| Metric | Value |\n"
        "| --- | --- |\n"
        "| Revenue | $100B |\n"
        "| Net Income | $25B |\n"
    )
    markdown = f"# TEST_DOC\n\n## Page 1\n\n{small_table}\n"
    chunks = chunker.chunk_markdown(markdown, "TEST_DOC")

    table_chunks = [c for c in chunks if c["has_table"]]
    assert all(not c["table_truncated"] for c in table_chunks)


def test_chunker_target_tokens(mock_openai):
    """Non-table text chunks should stay within a reasonable token range."""
    chunker = Chunker(mock_openai)

    # Generate ~2500 tokens of text to force multiple chunks
    long_text = _make_long_text(2500)
    markdown = f"# TEST_DOC\n\n## Page 1\n\n{long_text}\n"
    chunks = chunker.chunk_markdown(markdown, "TEST_DOC")

    text_chunks = [c for c in chunks if not c["has_table"]]
    # Each chunk should be within a generous but bounded range
    # (400 min, 900 max with tolerances for sentence splits)
    for chunk in text_chunks[:-1]:  # last chunk may be smaller
        assert chunk["token_count"] <= 900, (
            f"Chunk too large: {chunk['token_count']} tokens"
        )


def test_chunker_assigns_ids(mock_openai):
    """Chunk IDs follow the expected format."""
    chunker = Chunker(mock_openai)

    text = _make_long_text(1200)
    markdown = f"# AAPL_10K_2022\n\n## Page 1\n\n{text}\n"
    chunks = chunker.chunk_markdown(markdown, "AAPL_10K_2022")

    for i, chunk in enumerate(chunks):
        assert chunk["chunk_id"] == f"AAPL_10K_2022_chunk_{i:04d}"


def test_chunker_page_tracking(mock_openai):
    """Page numbers are correctly extracted from ## Page N headings."""
    chunker = Chunker(mock_openai)

    markdown = (
        "# TEST\n\n"
        "## Page 1\n\nFirst page content about revenue and earnings.\n\n"
        "## Page 2\n\nSecond page content about liabilities and assets.\n"
    )
    chunks = chunker.chunk_markdown(markdown, "TEST")

    pages = [c["page"] for c in chunks]
    assert 1 in pages or 2 in pages  # At least one page heading was tracked


# ---------------------------------------------------------------------------
# Embedder metadata tests
# ---------------------------------------------------------------------------


def test_chroma_metadata_scalar_types(mock_openai, mock_chroma, tmp_path):
    """_build_chroma_metadata returns only scalar values (no lists)."""
    embedder = Embedder(mock_openai, chroma_persist_dir=tmp_path)

    sample_chunk = {
        "chunk_id": "TEST_chunk_0000",
        "chunk_text": "Apple revenue was $394 billion in fiscal 2022.",
        "chunk_summary": "Apple's 2022 revenue was $394B.",
        "company": "AAPL",
        "year": "2022",
        "doc_type": "10K",
        "section": "Consolidated Statements",
        "page": 45,
        "doc_summary": "Apple 10-K 2022 annual filing.",
        "keywords": ["revenue", "net sales", "Apple", "fiscal 2022"],
        "has_table": False,
        "table_truncated": False,
        "token_count": 12,
    }

    metadata = embedder._build_chroma_metadata(sample_chunk)

    allowed_types = (str, int, float, bool)
    for key, value in metadata.items():
        assert isinstance(value, allowed_types), (
            f"Metadata field '{key}' has disallowed type {type(value).__name__}: {value!r}"
        )


def test_chroma_metadata_keywords_joined(mock_openai, mock_chroma, tmp_path):
    """keywords list is converted to comma-separated string."""
    embedder = Embedder(mock_openai, chroma_persist_dir=tmp_path)

    chunk = {
        "chunk_id": "X",
        "chunk_text": "text",
        "chunk_summary": "summary",
        "company": "AAPL", "year": "2022", "doc_type": "10K",
        "section": "S", "page": 1, "doc_summary": "D",
        "keywords": ["revenue", "net income", "Apple"],
        "has_table": False, "table_truncated": False, "token_count": 10,
    }

    metadata = embedder._build_chroma_metadata(chunk)
    assert metadata["keywords"] == "revenue,net income,Apple"
    assert isinstance(metadata["keywords"], str)


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_full_pipeline_single_doc(tmp_path):
    """
    Runs the full pipeline on a synthetic PDF fixture.
    Requires OPENAI_API_KEY environment variable.
    Skipped if key is not set.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        pytest.skip("OPENAI_API_KEY not set — skipping integration test")

    # Create a minimal text-based PDF for testing
    try:
        from reportlab.pdfgen import canvas as rl_canvas

        pdf_path = tmp_path / "AAPL_10K_2022.pdf"
        c = rl_canvas.Canvas(str(pdf_path))
        c.drawString(100, 750, "Apple Inc. 10-K Annual Report 2022")
        c.drawString(100, 720, "Total net sales: $394,328 million")
        c.drawString(100, 700, "Net income: $99,803 million")
        c.save()
    except ImportError:
        pytest.skip("reportlab not installed — skipping PDF creation in integration test")

    from openai import OpenAI
    from src.ingestion.pdf_converter import PDFConverter
    from src.ingestion.chunker import Chunker
    from src.ingestion.metadata import MetadataExtractor
    from src.ingestion.embedder import Embedder

    client = OpenAI(api_key=api_key)
    markdown_dir = tmp_path / "markdown"
    markdown_dir.mkdir()
    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir()
    vectorstore_dir = tmp_path / "vectorstore"
    vectorstore_dir.mkdir()

    converter = PDFConverter(client, markdown_dir)
    chunker = Chunker(client)
    extractor = MetadataExtractor(client)
    embedder = Embedder(client, vectorstore_dir)

    # Convert
    md_path = converter.convert(pdf_path)
    assert md_path.exists()
    markdown_text = md_path.read_text()
    assert "Apple" in markdown_text or "394" in markdown_text

    # Chunk
    chunks = chunker.chunk_markdown(markdown_text, "AAPL_10K_2022")
    assert len(chunks) >= 1

    # Enrich
    file_meta = extractor.parse_filename(pdf_path)
    assert file_meta["company"] == "AAPL"
    doc_summary = extractor.generate_doc_summary(markdown_text, file_meta)
    chunks = extractor.enrich_chunks(chunks, file_meta, doc_summary)

    # Embed + store
    count = embedder.embed_and_store(chunks)
    assert count == len(chunks)
    assert embedder.collection.count() >= 1
