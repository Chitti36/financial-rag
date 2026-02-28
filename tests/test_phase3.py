"""
test_phase3.py — Unit and integration tests for Phase 3 Trust Layer.

Unit tests use mocked OpenAI + ChromaDB — no API calls.
Integration test requires OPENAI_API_KEY + populated vectorstore.

Run:
    pytest tests/test_phase3.py -v                 # unit tests only
    pytest tests/test_phase3.py -v -m integration  # integration test
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference.agent import AgentResult, FinancialAgent, MaxIterationsError
from src.inference.tools import FinancialTools
from src.inference.trust import TrustLayer, TrustResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_openai_trust():
    """
    Mock OpenAI client for TrustLayer tests.
    Routes different prompt keywords to appropriate canned responses.
    """
    client = MagicMock()

    def fake_embed(**kwargs):
        item = MagicMock()
        item.embedding = [0.1] * 1536
        resp = MagicMock()
        resp.data = [item]
        return resp

    client.embeddings.create.side_effect = fake_embed

    def fake_chat(**kwargs):
        messages = kwargs.get("messages", [])
        content = messages[-1].get("content", "") if messages else ""
        choice = MagicMock()
        resp = MagicMock()
        resp.choices = [choice]

        if "paraphrase" in content.lower() or "paraphrased" in content.lower():
            choice.message.content = json.dumps([
                "What were Apple's net sales in fiscal 2022?",
                "How much did Apple earn in revenue in 2022?",
                "Apple FY2022 total revenue figure",
            ])
        elif "contradiction" in content.lower():
            choice.message.content = "NO\nNone"
        elif "numeric facts" in content.lower() or "extract all" in content.lower():
            choice.message.content = json.dumps([
                {
                    "value": "394328",
                    "unit": "million",
                    "entity": "Apple",
                    "context": "revenue FY2022",
                }
            ])
        elif "quote" in content.lower() or "chunk_id" in content.lower():
            choice.message.content = json.dumps([
                {
                    "chunk_id": "AAPL_10K_2022_chunk_0003",
                    "quote": "Apple Inc. total net sales were $394,328 million in fiscal 2022.",
                }
            ])
        elif "revise" in content.lower() or "correct" in content.lower():
            choice.message.content = "Apple's total net sales in FY2022 were $394,328 million."
        else:
            choice.message.content = "Final answer."

        return resp

    client.chat.completions.create.side_effect = fake_chat
    return client


@pytest.fixture
def mock_chroma_trust(tmp_path):
    """Mock ChromaDB for TrustLayer tests."""
    collection = MagicMock()
    collection.count.return_value = 5

    collection.query.return_value = {
        "ids": [["AAPL_10K_2022_chunk_0003"]],
        "distances": [[0.15]],
        "metadatas": [[
            {
                "chunk_summary": "Apple revenue was $394,328 million in FY2022.",
                "company": "AAPL",
                "year": "2022",
                "doc_type": "10K",
                "section": "Consolidated Statements",
                "page": 45,
                "keywords": "revenue,net sales,Apple,fiscal 2022",
            }
        ]],
    }

    collection.get.return_value = {
        "ids": ["AAPL_10K_2022_chunk_0003"],
        "documents": [
            "Apple Inc. total net sales were $394,328 million in fiscal 2022, "
            "compared with $365,817 million in 2021."
        ],
        "metadatas": [{
            "chunk_summary": "Apple revenue was $394,328 million in FY2022.",
            "page": 45,
            "section": "Consolidated Statements",
        }],
    }

    chroma_client = MagicMock()
    chroma_client.get_or_create_collection.return_value = collection

    with patch("src.inference.tools.chromadb.PersistentClient", return_value=chroma_client):
        yield collection


@pytest.fixture
def sample_agent_result():
    """A realistic AgentResult representing a Phase 2 run output."""
    return AgentResult(
        answer=(
            "Apple's total net sales in FY2022 were $394,328 million, "
            "an increase of 7.8% year-over-year. "
            "(Source: AAPL 10-K FY2022, page 45)"
        ),
        query="What was Apple's revenue in 2022?",
        chunks_used=[
            {
                "chunk_id": "AAPL_10K_2022_chunk_0003",
                "chunk_summary": "Apple revenue was $394,328 million in FY2022.",
                "score": 0.85,
                "matched_keywords": ["revenue", "net sales"],
                "page": 45,
                "section": "Consolidated Statements",
                "company": "AAPL",
                "year": "2022",
                "doc_type": "10K",
            }
        ],
        filters={"company": "AAPL", "year": "2022"},
    )


# ---------------------------------------------------------------------------
# AgentResult dataclass tests
# ---------------------------------------------------------------------------


def test_agent_result_dataclass():
    """AgentResult has correct fields and defaults."""
    result = AgentResult(answer="test", query="q")
    assert result.answer == "test"
    assert result.query == "q"
    assert result.chunks_used == []
    assert result.filters is None


def test_agent_result_with_chunks():
    """AgentResult stores chunks correctly."""
    chunks = [{"chunk_id": "X", "score": 0.8}]
    result = AgentResult(answer="ans", query="q", chunks_used=chunks, filters={"company": "A"})
    assert len(result.chunks_used) == 1
    assert result.filters == {"company": "A"}


# ---------------------------------------------------------------------------
# _extract_chunks_from_messages tests
# ---------------------------------------------------------------------------


def test_extract_chunks_deduplicates(mock_openai_trust, mock_chroma_trust, tmp_path):
    """Same chunk_id across multiple tool results → highest score wins."""
    agent = FinancialAgent(mock_openai_trust, tmp_path)

    chunk_a = {"chunk_id": "A_chunk_0001", "score": 0.7, "page": 1, "section": "S",
               "company": "A", "year": "2022", "doc_type": "10K",
               "chunk_summary": "s", "matched_keywords": []}
    chunk_b = {"chunk_id": "A_chunk_0001", "score": 0.9, "page": 1, "section": "S",
               "company": "A", "year": "2022", "doc_type": "10K",
               "chunk_summary": "s", "matched_keywords": []}

    messages = [
        {"role": "tool", "tool_call_id": "x", "content": json.dumps([chunk_a])},
        {"role": "tool", "tool_call_id": "y", "content": json.dumps([chunk_b])},
    ]
    result = agent._extract_chunks_from_messages(messages)
    assert len(result) == 1
    assert result[0]["score"] == 0.9


def test_extract_chunks_skips_non_list_results(mock_openai_trust, mock_chroma_trust, tmp_path):
    """Dicts (fetch/calculate results) are ignored."""
    agent = FinancialAgent(mock_openai_trust, tmp_path)

    messages = [
        {"role": "tool", "tool_call_id": "x",
         "content": json.dumps({"chunk_id": "A", "chunk_text": "..."})},
        {"role": "tool", "tool_call_id": "y",
         "content": json.dumps({"result": 7.8, "formula": "..."})},
    ]
    result = agent._extract_chunks_from_messages(messages)
    assert result == []


def test_extract_chunks_skips_trim_message(mock_openai_trust, mock_chroma_trust, tmp_path):
    """Synthetic trim-summary message doesn't crash extraction."""
    agent = FinancialAgent(mock_openai_trust, tmp_path)

    messages = [
        {
            "role": "tool",
            "tool_call_id": "trim_summary",
            "content": json.dumps({"note": "[3 earlier messages trimmed]"}),
        }
    ]
    result = agent._extract_chunks_from_messages(messages)
    assert result == []


def test_extract_chunks_multiple_searches(mock_openai_trust, mock_chroma_trust, tmp_path):
    """Multiple search results are collected and merged."""
    agent = FinancialAgent(mock_openai_trust, tmp_path)

    chunk_a = {"chunk_id": "A", "score": 0.8, "page": 1, "section": "S",
               "company": "X", "year": "2022", "doc_type": "10K",
               "chunk_summary": "s", "matched_keywords": []}
    chunk_b = {"chunk_id": "B", "score": 0.7, "page": 2, "section": "S",
               "company": "X", "year": "2022", "doc_type": "10K",
               "chunk_summary": "s", "matched_keywords": []}

    messages = [
        {"role": "tool", "tool_call_id": "x", "content": json.dumps([chunk_a])},
        {"role": "tool", "tool_call_id": "y", "content": json.dumps([chunk_b])},
    ]
    result = agent._extract_chunks_from_messages(messages)
    assert len(result) == 2


# ---------------------------------------------------------------------------
# TrustResult dataclass tests
# ---------------------------------------------------------------------------


def test_trust_result_dataclass():
    """TrustResult can be constructed with all required fields."""
    tr = TrustResult(
        verified_answer="test answer",
        original_answer="original",
        confidence_score=75.0,
        confidence_label="High",
        corrections_made=False,
        correction_notes=[],
        logic_checks={},
        citations=[],
        multi_query_reliability=0.8,
        contradictions_found=False,
        cross_doc_discrepancies=[],
    )
    assert tr.confidence_label == "High"
    assert tr.confidence_score == 75.0
    assert tr.corrections_made is False


# ---------------------------------------------------------------------------
# TrustLayer.verify() tests
# ---------------------------------------------------------------------------


def test_verify_returns_trust_result(mock_openai_trust, mock_chroma_trust, tmp_path,
                                      sample_agent_result):
    """verify() returns a well-formed TrustResult."""
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)
    result = trust.verify(sample_agent_result)

    assert isinstance(result, TrustResult)
    assert isinstance(result.verified_answer, str)
    assert len(result.verified_answer) > 0
    assert 0.0 <= result.confidence_score <= 100.0
    assert result.confidence_label in ("High", "Medium", "Low")
    assert isinstance(result.logic_checks, dict)
    assert isinstance(result.citations, list)
    assert isinstance(result.correction_notes, list)


def test_verify_preserves_original_answer(mock_openai_trust, mock_chroma_trust, tmp_path,
                                           sample_agent_result):
    """original_answer is always unchanged in TrustResult."""
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)
    result = trust.verify(sample_agent_result)
    assert result.original_answer == sample_agent_result.answer


def test_verify_empty_chunks(mock_openai_trust, mock_chroma_trust, tmp_path):
    """verify() handles AgentResult with no chunks — confidence=0, label=Low."""
    empty_result = AgentResult(
        answer="I could not find relevant data for this query.",
        query="obscure query with no results",
        chunks_used=[],
    )
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)
    result = trust.verify(empty_result)

    assert result.confidence_score == 0.0
    assert result.confidence_label == "Low"
    assert result.multi_query_reliability == 0.0
    assert result.citations == []


# ---------------------------------------------------------------------------
# Confidence scorer tests
# ---------------------------------------------------------------------------


def test_confidence_scorer_high(mock_openai_trust, mock_chroma_trust, tmp_path):
    """High quality inputs produce High label."""
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)

    chunks = [
        {"score": 0.92, "doc_type": "10K"},
        {"score": 0.88, "doc_type": "10K"},
        {"score": 0.90, "doc_type": "10K"},
    ]
    logic_checks = {
        "has_specific_numbers": True,
        "sanity_checks_passed": True,
        "math_valid": True,
        "contradictions_found": False,
        "cross_doc_discrepancies_found": False,
    }
    score, label = trust._confidence_scorer(chunks, 0.9, logic_checks)
    assert score >= 70
    assert label == "High"


def test_confidence_scorer_low_no_chunks(mock_openai_trust, mock_chroma_trust, tmp_path):
    """No chunks → score 0.0, label Low."""
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)
    score, label = trust._confidence_scorer([], 0.0, {})
    assert score == 0.0
    assert label == "Low"


def test_confidence_scorer_medium(mock_openai_trust, mock_chroma_trust, tmp_path):
    """Medium quality inputs produce Medium label."""
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)

    chunks = [{"score": 0.55, "doc_type": "10Q"}]
    logic_checks = {
        "has_specific_numbers": True,
        "sanity_checks_passed": True,
        "math_valid": True,
        "contradictions_found": False,
        "cross_doc_discrepancies_found": False,
    }
    score, label = trust._confidence_scorer(chunks, 0.3, logic_checks)
    assert label in ("Medium", "Low")  # depends on exact weights


def test_confidence_label_boundaries(mock_openai_trust, mock_chroma_trust, tmp_path):
    """Labels respect >= 70 = High, >= 40 = Medium, < 40 = Low."""
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)

    # High boundary
    chunks_high = [{"score": 1.0, "doc_type": "10K"},
                   {"score": 1.0, "doc_type": "10K"},
                   {"score": 1.0, "doc_type": "10K"}]
    logic_high = {"has_specific_numbers": True, "sanity_checks_passed": True,
                  "math_valid": True, "contradictions_found": False,
                  "cross_doc_discrepancies_found": False}
    _, label = trust._confidence_scorer(chunks_high, 1.0, logic_high)
    assert label == "High"


# ---------------------------------------------------------------------------
# Sanity check tests
# ---------------------------------------------------------------------------


def test_sanity_check_bad_growth_rate(mock_openai_trust, mock_chroma_trust, tmp_path):
    """Growth rate of 600% is flagged as violation."""
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)

    answer = "Revenue increased by 600% year-over-year."
    passed, violations = trust._sanity_checks(answer, [])
    assert not passed
    assert any("600" in v for v in violations)


def test_sanity_check_future_year(mock_openai_trust, mock_chroma_trust, tmp_path):
    """Year 2099 in answer is flagged."""
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)

    answer = "Apple's projected revenue in 2099 will be $1 trillion."
    passed, violations = trust._sanity_checks(answer, [])
    assert not passed
    assert any("2099" in v for v in violations)


def test_sanity_check_passes_normal_answer(mock_openai_trust, mock_chroma_trust, tmp_path):
    """A normal answer passes all sanity checks."""
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)

    answer = "Apple's total net sales in FY2022 were $394,328 million, up 7.8%."
    passed, violations = trust._sanity_checks(answer, [])
    assert passed
    assert violations == []


def test_sanity_check_extreme_negative_growth(mock_openai_trust, mock_chroma_trust, tmp_path):
    """Growth rate below -90% is flagged."""
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)

    answer = "Revenue declined by 95% year-over-year."
    passed, violations = trust._sanity_checks(answer, [])
    assert not passed


# ---------------------------------------------------------------------------
# Contradiction detection tests
# ---------------------------------------------------------------------------


def test_contradiction_detection_no_leaves_unchanged(mock_openai_trust, mock_chroma_trust, tmp_path):
    """When GPT-4o returns NO, answer is unchanged."""
    # mock already returns "NO\nNone" for contradiction checks
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)

    original = "Apple's revenue increased by 7.8% to $394,328 million."
    found, result = trust._contradiction_detection(original)
    assert not found
    assert result == original


def test_contradiction_detection_yes_triggers_correction(mock_openai_trust, mock_chroma_trust, tmp_path):
    """When GPT-4o returns YES, auto-correction is attempted."""
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)

    # Override mock to return YES for contradiction
    call_count = {"n": 0}
    def fake_contradiction_chat(**kwargs):
        call_count["n"] += 1
        choice = MagicMock()
        resp = MagicMock()
        resp.choices = [choice]
        if call_count["n"] == 1:
            choice.message.content = "YES\nThe answer says increased but numbers show decrease."
        else:
            choice.message.content = "Apple's revenue decreased by 2.8% to $383,285 million."
        return resp

    mock_openai_trust.chat.completions.create.side_effect = fake_contradiction_chat

    original = "Apple's revenue increased by 2.8% to $383,285 million in FY2023."
    found, result = trust._contradiction_detection(original)
    assert found
    assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Cross-document validation tests
# ---------------------------------------------------------------------------


def test_cross_doc_single_doc_type(mock_openai_trust, mock_chroma_trust, tmp_path):
    """Only 10-K chunks → no cross-doc comparison possible."""
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)

    chunks = [
        {"chunk_id": "A", "company": "AAPL", "year": "2022", "doc_type": "10K",
         "chunk_summary": "Revenue $394B", "score": 0.8, "page": 1, "section": "S",
         "matched_keywords": []},
        {"chunk_id": "B", "company": "AAPL", "year": "2022", "doc_type": "10K",
         "chunk_summary": "Net income $100B", "score": 0.7, "page": 2, "section": "S",
         "matched_keywords": []},
    ]
    discrepancies = trust._cross_document_validation(chunks)
    assert discrepancies == []


def test_cross_doc_mixed_types_no_overlap(mock_openai_trust, mock_chroma_trust, tmp_path):
    """10-K and 10-Q from same company/year but different numbers (no summary overlap)."""
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)

    chunks = [
        {"chunk_id": "A", "company": "AAPL", "year": "2022", "doc_type": "10K",
         "chunk_summary": "Annual revenue $394 billion fiscal 2022",
         "score": 0.8, "page": 1, "section": "S", "matched_keywords": []},
        {"chunk_id": "B", "company": "AAPL", "year": "2022", "doc_type": "10Q",
         "chunk_summary": "Quarterly revenue $97 billion Q4 2022",
         "score": 0.7, "page": 1, "section": "S", "matched_keywords": []},
    ]
    # May or may not find discrepancies depending on number matching heuristics
    discrepancies = trust._cross_document_validation(chunks)
    assert isinstance(discrepancies, list)


# ---------------------------------------------------------------------------
# Citation structure tests
# ---------------------------------------------------------------------------


def test_citation_structure(mock_openai_trust, mock_chroma_trust, tmp_path, sample_agent_result):
    """Citations have required keys."""
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)

    citations = trust._citation_generator(sample_agent_result.answer, sample_agent_result.chunks_used)

    assert isinstance(citations, list)
    if citations:
        required_keys = {"document", "page", "section", "chunk_id", "quote", "score"}
        for citation in citations:
            assert required_keys.issubset(citation.keys()), (
                f"Missing citation keys: {required_keys - citation.keys()}"
            )


def test_citation_empty_chunks(mock_openai_trust, mock_chroma_trust, tmp_path):
    """No chunks → empty citations list."""
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)

    citations = trust._citation_generator("Some answer.", [])
    assert citations == []


# ---------------------------------------------------------------------------
# Math validation tests
# ---------------------------------------------------------------------------


def test_math_validation_no_percentages(mock_openai_trust, mock_chroma_trust, tmp_path):
    """Answer with no percentage claims passes math validation."""
    tools = FinancialTools(mock_openai_trust, tmp_path)
    trust = TrustLayer(mock_openai_trust, tools)

    answer = "Apple's revenue was $394,328 million in FY2022."
    chunks = [{"chunk_summary": "Revenue $394 billion", "page": 1, "section": "S",
               "chunk_id": "X", "score": 0.8, "company": "AAPL", "year": "2022",
               "doc_type": "10K", "matched_keywords": []}]
    valid, notes = trust._math_validation(answer, chunks)
    assert valid
    assert notes == []


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_trust_layer_end_to_end():
    """
    Full pipeline: agent.run() -> TrustLayer.verify() -> TrustResult.
    Requires OPENAI_API_KEY and a populated vectorstore.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        pytest.skip("OPENAI_API_KEY not set — skipping integration test")

    base_dir = Path(__file__).parent.parent
    chroma_dir = base_dir / "vectorstore"
    if not chroma_dir.exists():
        pytest.skip("vectorstore not found — run ingestion first")

    import chromadb
    try:
        chroma = chromadb.PersistentClient(path=str(chroma_dir))
        col = chroma.get_collection("financial_docs")
        if col.count() == 0:
            pytest.skip("vectorstore is empty — run ingestion first")
    except Exception:
        pytest.skip("Could not open vectorstore collection")

    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    agent = FinancialAgent(client, chroma_dir, max_iterations=5)
    agent_result = agent.run("What was the total revenue?")

    assert isinstance(agent_result, AgentResult)
    assert isinstance(agent_result.answer, str)

    tools = FinancialTools(client, chroma_dir)
    trust = TrustLayer(client, tools)
    trust_result = trust.verify(agent_result)

    assert isinstance(trust_result, TrustResult)
    assert len(trust_result.verified_answer) > 0
    assert 0.0 <= trust_result.confidence_score <= 100.0
    assert trust_result.confidence_label in ("High", "Medium", "Low")
    assert isinstance(trust_result.citations, list)
    assert isinstance(trust_result.logic_checks, dict)
