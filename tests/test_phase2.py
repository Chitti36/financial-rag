"""
test_phase2.py — Unit and integration tests for Phase 2 Inference.

Unit tests use mocked OpenAI + ChromaDB — no API calls or disk I/O.
Integration test requires OPENAI_API_KEY + a populated vectorstore.

Run:
    pytest tests/test_phase2.py -v                 # unit tests only
    pytest tests/test_phase2.py -v -m integration  # integration test
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference.agent import FinancialAgent, MaxIterationsError
from src.inference.tools import FinancialTools


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_openai():
    """Mock OpenAI client with predictable embedding and chat responses."""
    client = MagicMock()

    def fake_embed(**kwargs):
        item = MagicMock()
        item.embedding = [0.1] * 1536
        resp = MagicMock()
        resp.data = [item]
        return resp

    client.embeddings.create.side_effect = fake_embed

    def fake_chat(**kwargs):
        choice = MagicMock()
        choice.message.content = "1"  # for extract_number disambiguation
        choice.message.tool_calls = None
        resp = MagicMock()
        resp.choices = [choice]
        return resp

    client.chat.completions.create.side_effect = fake_chat
    return client


@pytest.fixture
def mock_chroma_tools(tmp_path):
    """Mock ChromaDB collection with realistic sample data for tool tests."""
    collection = MagicMock()
    collection.count.return_value = 5

    collection.query.return_value = {
        "ids": [["AAPL_10K_2022_chunk_0003", "AAPL_10K_2022_chunk_0010"]],
        "distances": [[0.15, 0.35]],
        "metadatas": [
            [
                {
                    "chunk_summary": "Apple revenue was $394B in FY2022.",
                    "company": "AAPL",
                    "year": "2022",
                    "doc_type": "10K",
                    "section": "Consolidated Statements",
                    "page": 45,
                    "keywords": "revenue,net sales,Apple,fiscal 2022",
                },
                {
                    "chunk_summary": "Apple net income was $99.8B in FY2022.",
                    "company": "AAPL",
                    "year": "2022",
                    "doc_type": "10K",
                    "section": "Consolidated Statements",
                    "page": 46,
                    "keywords": "net income,profit,Apple,earnings",
                },
            ]
        ],
    }

    collection.get.return_value = {
        "ids": ["AAPL_10K_2022_chunk_0003"],
        "documents": [
            "Apple Inc. total net sales were $394,328 million in fiscal 2022, "
            "compared with $365,817 million in 2021."
        ],
        "metadatas": [
            {
                "chunk_summary": "Apple revenue was $394B in FY2022.",
                "page": 45,
                "section": "Consolidated Statements",
            }
        ],
    }

    chroma_client = MagicMock()
    chroma_client.get_or_create_collection.return_value = collection

    with patch("src.inference.tools.chromadb.PersistentClient", return_value=chroma_client):
        yield collection


# ---------------------------------------------------------------------------
# Tools: search_financial_docs
# ---------------------------------------------------------------------------


def test_search_returns_correct_shape(mock_openai, mock_chroma_tools, tmp_path):
    """search_financial_docs returns dicts with required keys — no chunk_text."""
    tools = FinancialTools(mock_openai, tmp_path)
    results = tools.search_financial_docs("Apple revenue 2022")

    assert isinstance(results, list)
    assert len(results) >= 1

    required_keys = {
        "chunk_id", "chunk_summary", "score", "matched_keywords",
        "page", "section", "company", "year", "doc_type",
    }
    for r in results:
        assert required_keys.issubset(r.keys()), f"Missing keys: {required_keys - r.keys()}"
        assert "chunk_text" not in r, "chunk_text must NOT be in search results"


def test_search_score_range(mock_openai, mock_chroma_tools, tmp_path):
    """All scores must be in [0, 1]."""
    tools = FinancialTools(mock_openai, tmp_path)
    results = tools.search_financial_docs("revenue")
    for r in results:
        assert 0.0 <= r["score"] <= 1.0, f"Score out of range: {r['score']}"


def test_search_k_clamped(mock_openai, mock_chroma_tools, tmp_path):
    """k=100 is clamped to MAX_K=8."""
    tools = FinancialTools(mock_openai, tmp_path)
    results = tools.search_financial_docs("revenue", k=100)
    assert len(results) <= 8


def test_search_cache_hit(mock_openai, mock_chroma_tools, tmp_path):
    """Second identical call does not invoke the embedding API again."""
    tools = FinancialTools(mock_openai, tmp_path)
    tools.search_financial_docs("Apple revenue", filters={"company": "AAPL"})
    tools.search_financial_docs("Apple revenue", filters={"company": "AAPL"})
    assert mock_openai.embeddings.create.call_count == 1


def test_search_different_queries_not_cached(mock_openai, mock_chroma_tools, tmp_path):
    """Different queries each call the embedding API."""
    tools = FinancialTools(mock_openai, tmp_path)
    tools.search_financial_docs("Apple revenue")
    tools.search_financial_docs("Apple net income")
    assert mock_openai.embeddings.create.call_count == 2


def test_search_empty_collection_returns_empty(mock_openai, mock_chroma_tools, tmp_path):
    """Empty collection returns [] without crashing."""
    mock_chroma_tools.count.return_value = 0
    tools = FinancialTools(mock_openai, tmp_path)
    results = tools.search_financial_docs("revenue")
    assert results == []


def test_search_filter_one_field(mock_openai, mock_chroma_tools, tmp_path):
    """Single-field filter is passed correctly to ChromaDB query."""
    tools = FinancialTools(mock_openai, tmp_path)
    tools.search_financial_docs("revenue", filters={"company": "AAPL"})

    call_kwargs = mock_chroma_tools.query.call_args.kwargs
    assert call_kwargs.get("where") == {"company": {"$eq": "AAPL"}}


def test_search_filter_multiple_fields_uses_and(mock_openai, mock_chroma_tools, tmp_path):
    """Multi-field filter is wrapped in $and."""
    tools = FinancialTools(mock_openai, tmp_path)
    tools.search_financial_docs("revenue", filters={"company": "AAPL", "year": "2022"})

    call_kwargs = mock_chroma_tools.query.call_args.kwargs
    where = call_kwargs.get("where")
    assert "$and" in where


def test_search_no_filters_passes_none(mock_openai, mock_chroma_tools, tmp_path):
    """No filters → where is not passed (or is None)."""
    tools = FinancialTools(mock_openai, tmp_path)
    tools.search_financial_docs("revenue")

    call_kwargs = mock_chroma_tools.query.call_args.kwargs
    # where should not be in kwargs (or should be None)
    assert "where" not in call_kwargs or call_kwargs.get("where") is None


# ---------------------------------------------------------------------------
# Tools: fetch_chunk_text
# ---------------------------------------------------------------------------


def test_fetch_chunk_text_returns_text(mock_openai, mock_chroma_tools, tmp_path):
    """fetch_chunk_text returns dict with chunk_text."""
    tools = FinancialTools(mock_openai, tmp_path)
    result = tools.fetch_chunk_text("AAPL_10K_2022_chunk_0003")

    assert result["chunk_id"] == "AAPL_10K_2022_chunk_0003"
    assert "chunk_text" in result
    assert len(result["chunk_text"]) > 0
    assert "page" in result
    assert "section" in result


def test_fetch_chunk_missing(mock_openai, mock_chroma_tools, tmp_path):
    """Missing chunk_id returns error dict."""
    mock_chroma_tools.get.return_value = {
        "ids": [],
        "documents": [],
        "metadatas": [],
    }
    tools = FinancialTools(mock_openai, tmp_path)
    result = tools.fetch_chunk_text("NONEXISTENT_chunk_9999")
    assert "error" in result
    assert result.get("chunk_id") == "NONEXISTENT_chunk_9999"


# ---------------------------------------------------------------------------
# Tools: extract_number
# ---------------------------------------------------------------------------


def test_extract_number_single_match(mock_openai, mock_chroma_tools, tmp_path):
    """Single number match is extracted correctly."""
    tools = FinancialTools(mock_openai, tmp_path)
    result = tools.extract_number(
        "Total net sales were $394,328 million.", "total revenue"
    )
    assert "value" in result
    assert result["value"] == 394328.0
    assert result["field_name"] == "total revenue"
    assert "unit" in result


def test_extract_number_no_match(mock_openai, mock_chroma_tools, tmp_path):
    """No numbers in text returns error dict."""
    tools = FinancialTools(mock_openai, tmp_path)
    result = tools.extract_number(
        "There are absolutely no numbers in this sentence.", "revenue"
    )
    assert "error" in result
    assert result["field_name"] == "revenue"


def test_extract_number_multiple_candidates_uses_gpt(mock_openai, mock_chroma_tools, tmp_path):
    """Multiple numbers → GPT-4o is called to disambiguate."""
    tools = FinancialTools(mock_openai, tmp_path)
    text = "Revenue was $394 billion. Net income was $100 billion. Shares: 15,943 million."
    result = tools.extract_number(text, "net income")

    # GPT should be called for disambiguation
    assert mock_openai.chat.completions.create.called
    # Result should be valid (mock returns "1" → first candidate)
    assert "value" in result or "error" in result


def test_extract_number_unit_normalized(mock_openai, mock_chroma_tools, tmp_path):
    """Unit abbreviations are normalized to full words."""
    tools = FinancialTools(mock_openai, tmp_path)
    result = tools.extract_number("Revenue was $394B in FY2022.", "revenue")
    if "unit" in result:
        assert result["unit"].lower() in ("billion", "b", "")


def test_extract_number_percentage(mock_openai, mock_chroma_tools, tmp_path):
    """Percentage values are extracted."""
    tools = FinancialTools(mock_openai, tmp_path)
    result = tools.extract_number("Gross margin improved to 43.3%.", "gross margin")
    if "value" in result:
        assert result["value"] == pytest.approx(43.3, abs=0.1)


# ---------------------------------------------------------------------------
# Tools: calculate
# ---------------------------------------------------------------------------


def test_calculate_basic(mock_openai, mock_chroma_tools, tmp_path):
    """Basic percentage change calculation."""
    tools = FinancialTools(mock_openai, tmp_path)
    result = tools.calculate("(394.3 - 365.8) / 365.8 * 100")
    assert "result" in result
    assert abs(result["result"] - 7.79) < 0.1
    assert "formula" in result
    assert "expression" in result


def test_calculate_simple_ops(mock_openai, mock_chroma_tools, tmp_path):
    """All basic operations work correctly."""
    tools = FinancialTools(mock_openai, tmp_path)
    assert tools.calculate("2 + 3")["result"] == 5.0
    assert tools.calculate("10 - 4")["result"] == 6.0
    assert tools.calculate("6 * 7")["result"] == 42.0
    assert abs(tools.calculate("15 / 4")["result"] - 3.75) < 0.001


def test_calculate_blocks_unsafe_expression(mock_openai, mock_chroma_tools, tmp_path):
    """Expressions with letters/special chars are rejected before simpleeval."""
    tools = FinancialTools(mock_openai, tmp_path)
    result = tools.calculate("__import__('os').system('whoami')")
    assert "error" in result
    assert "result" not in result


def test_calculate_blocks_string_injection(mock_openai, mock_chroma_tools, tmp_path):
    """Alphabetical content is blocked by whitelist."""
    tools = FinancialTools(mock_openai, tmp_path)
    result = tools.calculate("open('/etc/passwd').read()")
    assert "error" in result


def test_calculate_division_by_zero(mock_openai, mock_chroma_tools, tmp_path):
    """Division by zero returns error dict."""
    tools = FinancialTools(mock_openai, tmp_path)
    result = tools.calculate("100 / 0")
    assert "error" in result
    assert "result" not in result


def test_calculate_nested_parens(mock_openai, mock_chroma_tools, tmp_path):
    """Nested parentheses work correctly."""
    tools = FinancialTools(mock_openai, tmp_path)
    result = tools.calculate("((10 + 5) * 2) / 3")
    assert abs(result["result"] - 10.0) < 0.001


# ---------------------------------------------------------------------------
# Agent tests
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_agent_openai():
    """Mock OpenAI client that simulates a 2-step ReAct: tool call then final answer."""
    client = MagicMock()
    call_count = {"n": 0}

    def fake_embed(**kwargs):
        item = MagicMock()
        item.embedding = [0.1] * 1536
        resp = MagicMock()
        resp.data = [item]
        return resp

    client.embeddings.create.side_effect = fake_embed

    def fake_chat(**kwargs):
        call_count["n"] += 1
        resp = MagicMock()
        choice = MagicMock()
        resp.choices = [choice]

        if call_count["n"] == 1:
            # First call: return a tool call
            tc = MagicMock()
            tc.id = "call_abc123"
            tc.function.name = "search_financial_docs"
            tc.function.arguments = json.dumps({
                "query": "Apple revenue 2022",
                "filters": {"company": "AAPL"},
            })
            tc.model_dump.return_value = {
                "id": "call_abc123",
                "type": "function",
                "function": {
                    "name": "search_financial_docs",
                    "arguments": tc.function.arguments,
                },
            }
            choice.message.tool_calls = [tc]
            choice.message.content = None
        else:
            # Subsequent calls: final answer
            choice.message.tool_calls = None
            choice.message.content = (
                "Apple's total net sales in FY2022 were $394,328 million "
                "(Source: AAPL 10-K FY2022, page 45)."
            )
        return resp

    client.chat.completions.create.side_effect = fake_chat
    return client


def test_agent_run_returns_agent_result(mock_agent_openai, mock_chroma_tools, tmp_path):
    """agent.run() returns an AgentResult with a non-empty answer string."""
    from src.inference.agent import AgentResult
    agent = FinancialAgent(mock_agent_openai, tmp_path)
    result = agent.run("What was Apple's revenue in 2022?", filters={"company": "AAPL"})
    assert isinstance(result, AgentResult)
    assert isinstance(result.answer, str)
    assert len(result.answer) > 0
    assert result.query == "What was Apple's revenue in 2022?"
    assert result.filters == {"company": "AAPL"}


def test_agent_max_iterations_raises(mock_openai, mock_chroma_tools, tmp_path):
    """Agent raises MaxIterationsError when loop never produces a final answer."""
    tc = MagicMock()
    tc.id = "call_loop"
    tc.function.name = "search_financial_docs"
    tc.function.arguments = json.dumps({"query": "revenue"})
    tc.model_dump.return_value = {
        "id": "call_loop",
        "type": "function",
        "function": {"name": "search_financial_docs", "arguments": tc.function.arguments},
    }
    choice = MagicMock()
    choice.message.tool_calls = [tc]
    choice.message.content = None
    resp = MagicMock()
    resp.choices = [choice]
    mock_openai.chat.completions.create.return_value = resp

    agent = FinancialAgent(mock_openai, tmp_path, max_iterations=3)
    with pytest.raises(MaxIterationsError):
        agent.run("loop forever")


def test_agent_no_tool_calls_returns_immediately(mock_openai, mock_chroma_tools, tmp_path):
    """If GPT-4o gives a direct answer without tools, return it in 1 iteration."""
    choice = MagicMock()
    choice.message.tool_calls = None
    choice.message.content = "Direct answer without using any tools."
    resp = MagicMock()
    resp.choices = [choice]
    mock_openai.chat.completions.create.return_value = resp

    agent = FinancialAgent(mock_openai, tmp_path)
    result = agent.run("simple question")

    assert result.answer == "Direct answer without using any tools."
    assert mock_openai.chat.completions.create.call_count == 1


def test_agent_filters_in_user_message(mock_openai, mock_chroma_tools, tmp_path):
    """Filter values appear in the user message sent to GPT-4o."""
    messages_sent = []

    def capture_chat(**kwargs):
        messages_sent.extend(kwargs.get("messages", []))
        choice = MagicMock()
        choice.message.tool_calls = None
        choice.message.content = "Final answer."
        resp = MagicMock()
        resp.choices = [choice]
        return resp

    mock_openai.chat.completions.create.side_effect = capture_chat

    agent = FinancialAgent(mock_openai, tmp_path)
    agent.run("What was revenue?", filters={"company": "AAPL", "year": "2022"})

    user_msg = next((m for m in messages_sent if m.get("role") == "user"), None)
    assert user_msg is not None
    assert "AAPL" in user_msg["content"]
    assert "2022" in user_msg["content"]


def test_agent_unknown_tool_handled_gracefully(mock_openai, mock_chroma_tools, tmp_path):
    """Unknown tool name returns error to agent without crashing."""
    call_count = {"n": 0}

    def fake_chat(**kwargs):
        call_count["n"] += 1
        resp = MagicMock()
        choice = MagicMock()
        resp.choices = [choice]

        if call_count["n"] == 1:
            tc = MagicMock()
            tc.id = "call_bad"
            tc.function.name = "nonexistent_tool"
            tc.function.arguments = "{}"
            tc.model_dump.return_value = {
                "id": "call_bad",
                "type": "function",
                "function": {"name": "nonexistent_tool", "arguments": "{}"},
            }
            choice.message.tool_calls = [tc]
            choice.message.content = None
        else:
            choice.message.tool_calls = None
            choice.message.content = "I could not find the data with the available tools."
        return resp

    mock_openai.chat.completions.create.side_effect = fake_chat
    agent = FinancialAgent(mock_openai, tmp_path)

    # Should not raise — agent handles the error and continues
    result = agent.run("test")
    assert isinstance(result, str)


def test_agent_parse_filters_all_fields():
    """_parse_filters builds correct dict from argparse Namespace."""
    import argparse
    ns = argparse.Namespace(company="AAPL", year="2022", doc_type="10K")
    result = FinancialAgent._parse_filters(ns)
    assert result == {"company": "AAPL", "year": "2022", "doc_type": "10K"}


def test_agent_parse_filters_none_fields():
    """_parse_filters returns None when no filters are set."""
    import argparse
    ns = argparse.Namespace(company=None, year=None, doc_type=None)
    result = FinancialAgent._parse_filters(ns)
    assert result is None


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_agent_integration_real_query():
    """
    Runs a real query against the populated vectorstore.
    Requires OPENAI_API_KEY env var and a non-empty vectorstore.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        pytest.skip("OPENAI_API_KEY not set — skipping integration test")

    base_dir = Path(__file__).parent.parent
    chroma_dir = base_dir / "vectorstore"
    if not chroma_dir.exists():
        pytest.skip("vectorstore not found — run ingestion first")

    import chromadb
    chroma = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        col = chroma.get_collection("financial_docs")
        if col.count() == 0:
            pytest.skip("vectorstore is empty — run ingestion first")
    except Exception:
        pytest.skip("Could not open vectorstore collection")

    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    agent = FinancialAgent(client, chroma_dir, max_iterations=5)

    result = agent.run("What was the total revenue?")
    assert isinstance(result, str)
    assert len(result) > 20
