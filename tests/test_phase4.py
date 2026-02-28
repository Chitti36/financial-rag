"""
test_phase4.py — Unit tests for Phase 4 Response Formatter.

Tests the ResponseFormatter class across all confidence levels,
citation rendering, metadata blocks, uncertainty warnings,
correction notes, and JSON output.

Run:
    pytest tests/test_phase4.py -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference.formatter import ResponseFormatter
from src.inference.trust import TrustResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_trust_result(**overrides) -> TrustResult:
    """Returns a TrustResult with sane defaults, optionally overridden."""
    defaults = dict(
        verified_answer="Apple's revenue in FY2022 was $394,328 million.",
        original_answer="Apple's revenue in FY2022 was $394,328 million.",
        confidence_score=75.0,
        confidence_label="High",
        corrections_made=False,
        correction_notes=[],
        logic_checks={
            "sanity_checks": {"passed": True, "violations": []},
            "sanity_checks_passed": True,
            "math_valid": True,
            "math_validation": {"all_valid": True, "notes": []},
            "contradictions_found": False,
            "contradiction_detection": {"found": False},
            "cross_doc_discrepancies_found": False,
            "cross_doc_validation": {"discrepancies": []},
            "multi_query": {"reliability": 0.8},
            "has_specific_numbers": True,
        },
        citations=[
            {
                "document": "AAPL 10K 2022",
                "page": 45,
                "section": "Consolidated Statements",
                "chunk_id": "AAPL_10K_2022_chunk_0012",
                "quote": "Total net sales were $394,328 million in fiscal 2022.",
                "score": 0.91,
            }
        ],
        multi_query_reliability=0.8,
        contradictions_found=False,
        cross_doc_discrepancies=[],
    )
    defaults.update(overrides)
    return TrustResult(**defaults)


# ---------------------------------------------------------------------------
# Confidence badge
# ---------------------------------------------------------------------------


def test_badge_high():
    f = ResponseFormatter()
    assert f._confidence_badge("High") == "✅"


def test_badge_medium():
    f = ResponseFormatter()
    assert f._confidence_badge("Medium") == "⚠️"


def test_badge_low():
    f = ResponseFormatter()
    assert f._confidence_badge("Low") == "❌"


def test_badge_unknown():
    f = ResponseFormatter()
    assert f._confidence_badge("Unknown") == "❓"


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------


def test_header_high_confidence():
    result = make_trust_result(confidence_score=82.5, confidence_label="High")
    f = ResponseFormatter()
    header = f._format_header(result)
    assert "✅" in header
    assert "82.5%" in header
    assert "High" in header


def test_header_medium_confidence():
    result = make_trust_result(confidence_score=55.0, confidence_label="Medium")
    f = ResponseFormatter()
    header = f._format_header(result)
    assert "⚠️" in header
    assert "55.0%" in header


def test_header_low_confidence():
    result = make_trust_result(confidence_score=20.0, confidence_label="Low")
    f = ResponseFormatter()
    header = f._format_header(result)
    assert "❌" in header
    assert "20.0%" in header


# ---------------------------------------------------------------------------
# Answer block
# ---------------------------------------------------------------------------


def test_answer_no_correction():
    result = make_trust_result(corrections_made=False)
    f = ResponseFormatter()
    block = f._format_answer(result)
    assert "auto-corrected" not in block.lower()
    assert result.verified_answer in block


def test_answer_with_correction_note():
    result = make_trust_result(
        corrections_made=True,
        correction_notes=["Corrected revenue: 390000 → 394328 million"],
    )
    f = ResponseFormatter()
    block = f._format_answer(result)
    assert "auto-corrected" in block.lower()
    assert result.verified_answer in block


# ---------------------------------------------------------------------------
# Metadata block
# ---------------------------------------------------------------------------


def test_metadata_sanity_passed():
    result = make_trust_result()
    f = ResponseFormatter()
    meta = f._format_metadata(result)
    assert "Sanity Checks" in meta
    assert "✓ Passed" in meta


def test_metadata_sanity_failed_shows_violations():
    result = make_trust_result(
        logic_checks={
            "sanity_checks": {
                "passed": False,
                "violations": ["Growth rate 600.0% is outside expected range."],
            },
            "sanity_checks_passed": False,
            "math_valid": True,
            "math_validation": {"all_valid": True, "notes": []},
            "contradictions_found": False,
            "contradiction_detection": {"found": False},
            "cross_doc_discrepancies_found": False,
            "cross_doc_validation": {"discrepancies": []},
            "multi_query": {"reliability": 0.5},
            "has_specific_numbers": True,
        }
    )
    f = ResponseFormatter()
    meta = f._format_metadata(result)
    assert "✗ Failed" in meta
    assert "600.0%" in meta


def test_metadata_math_validation_shown():
    result = make_trust_result()
    f = ResponseFormatter()
    meta = f._format_metadata(result)
    assert "Math Validation" in meta


def test_metadata_math_skipped_no_chunks():
    result = make_trust_result(
        logic_checks={
            "sanity_checks": {"passed": True, "violations": []},
            "sanity_checks_passed": True,
            "math_valid": True,
            "math_validation": {"skipped": "no chunks used"},
            "contradictions_found": False,
            "contradiction_detection": {"found": False},
            "cross_doc_discrepancies_found": False,
            "cross_doc_validation": {"skipped": "no chunks used"},
            "multi_query": {"skipped": "no chunks used"},
            "has_specific_numbers": False,
        }
    )
    f = ResponseFormatter()
    meta = f._format_metadata(result)
    assert "no chunks retrieved" in meta.lower()


def test_metadata_correction_notes_shown():
    result = make_trust_result(
        corrections_made=True,
        correction_notes=["Revenue corrected: 300B → 394B"],
    )
    f = ResponseFormatter()
    meta = f._format_metadata(result)
    assert "Self-Correction : YES" in meta
    assert "Revenue corrected" in meta


def test_metadata_no_corrections():
    result = make_trust_result(corrections_made=False)
    f = ResponseFormatter()
    meta = f._format_metadata(result)
    assert "No corrections needed" in meta


def test_metadata_contradiction_detected():
    result = make_trust_result(contradictions_found=True)
    f = ResponseFormatter()
    meta = f._format_metadata(result)
    assert "Contradictions  : YES" in meta


def test_metadata_cross_doc_discrepancy():
    discrepancies = [
        {
            "company": "AAPL",
            "year": "2022",
            "value_10k": 394328.0,
            "value_10q": 390000.0,
            "delta_pct": 1.11,
        }
    ]
    result = make_trust_result(cross_doc_discrepancies=discrepancies)
    f = ResponseFormatter()
    meta = f._format_metadata(result)
    assert "1 discrepancy" in meta.lower()
    assert "AAPL" in meta


# ---------------------------------------------------------------------------
# Citations block
# ---------------------------------------------------------------------------


def test_citations_rendered():
    result = make_trust_result()
    f = ResponseFormatter()
    cites = f._format_citations(result)
    assert "📚 Sources" in cites
    assert "AAPL 10K 2022" in cites
    assert "p.45" in cites
    assert "Total net sales" in cites


def test_citations_empty_returns_empty_string():
    result = make_trust_result(citations=[])
    f = ResponseFormatter()
    assert f._format_citations(result) == ""


def test_citations_no_quote_still_renders():
    result = make_trust_result(
        citations=[
            {
                "document": "AAPL 10K 2022",
                "page": 10,
                "section": "Management Discussion",
                "chunk_id": "AAPL_10K_2022_chunk_0001",
                "quote": "",
                "score": 0.75,
            }
        ]
    )
    f = ResponseFormatter()
    cites = f._format_citations(result)
    assert "AAPL 10K 2022" in cites
    # No quote line should appear
    assert '"' not in cites


def test_citations_multiple_numbered():
    citations = [
        {
            "document": f"DOC{i}",
            "page": i,
            "section": "",
            "chunk_id": f"chunk_{i:04d}",
            "quote": "",
            "score": 0.5,
        }
        for i in range(1, 4)
    ]
    result = make_trust_result(citations=citations)
    f = ResponseFormatter()
    cites = f._format_citations(result)
    assert "[1]" in cites
    assert "[2]" in cites
    assert "[3]" in cites


def test_citations_score_shown():
    result = make_trust_result()
    f = ResponseFormatter()
    cites = f._format_citations(result)
    assert "score: 0.910" in cites


# ---------------------------------------------------------------------------
# Uncertainty warnings
# ---------------------------------------------------------------------------


def test_no_warning_for_high_confidence():
    result = make_trust_result(confidence_score=85.0, confidence_label="High")
    f = ResponseFormatter()
    assert f._format_uncertainty_warning(result) == ""


def test_warning_for_medium_confidence():
    result = make_trust_result(confidence_score=55.0, confidence_label="Medium")
    f = ResponseFormatter()
    warning = f._format_uncertainty_warning(result)
    assert "MEDIUM CONFIDENCE" in warning


def test_warning_for_low_confidence():
    result = make_trust_result(
        confidence_score=25.0,
        confidence_label="Low",
        citations=[{"document": "X", "page": 1, "section": "", "chunk_id": "x", "quote": "", "score": 0.2}],
    )
    f = ResponseFormatter()
    warning = f._format_uncertainty_warning(result)
    assert "LOW CONFIDENCE" in warning


def test_warning_for_no_citations():
    result = make_trust_result(citations=[])
    f = ResponseFormatter()
    warning = f._format_uncertainty_warning(result)
    assert "No source documents" in warning


# ---------------------------------------------------------------------------
# Full format() output
# ---------------------------------------------------------------------------


def test_full_format_high_confidence_contains_all_sections():
    result = make_trust_result()
    f = ResponseFormatter()
    output = f.format(result)

    assert "✅" in output
    assert "Verification Details" in output
    assert "📚 Sources" in output
    assert result.verified_answer in output


def test_full_format_low_confidence_has_warning():
    result = make_trust_result(
        confidence_score=15.0,
        confidence_label="Low",
        citations=[{"document": "X", "page": 1, "section": "", "chunk_id": "x", "quote": "", "score": 0.1}],
    )
    f = ResponseFormatter()
    output = f.format(result)
    assert "LOW CONFIDENCE" in output
    assert "❌" in output


def test_full_format_no_citations_has_warning():
    result = make_trust_result(citations=[])
    f = ResponseFormatter()
    output = f.format(result)
    assert "No source documents" in output


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------


def test_format_json_has_required_keys():
    result = make_trust_result()
    f = ResponseFormatter()
    d = f.format_json(result)

    assert "answer" in d
    assert "confidence" in d
    assert "corrections" in d
    assert "checks" in d
    assert "citations" in d


def test_format_json_confidence_fields():
    result = make_trust_result(confidence_score=78.3, confidence_label="High")
    f = ResponseFormatter()
    d = f.format_json(result)

    assert d["confidence"]["score"] == 78.3
    assert d["confidence"]["label"] == "High"


def test_format_json_corrections():
    result = make_trust_result(
        corrections_made=True,
        correction_notes=["Fixed revenue figure"],
    )
    f = ResponseFormatter()
    d = f.format_json(result)

    assert d["corrections"]["made"] is True
    assert "Fixed revenue figure" in d["corrections"]["notes"]


def test_format_json_citations_list():
    result = make_trust_result()
    f = ResponseFormatter()
    d = f.format_json(result)

    assert isinstance(d["citations"], list)
    assert len(d["citations"]) == 1
    assert d["citations"][0]["document"] == "AAPL 10K 2022"


def test_format_json_checks_block():
    result = make_trust_result()
    f = ResponseFormatter()
    d = f.format_json(result)

    checks = d["checks"]
    assert "multi_query_reliability" in checks
    assert "contradictions_found" in checks
    assert "sanity_passed" in checks
    assert "math_valid" in checks
    assert "cross_doc_discrepancies" in checks


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_format_does_not_crash_with_missing_logic_check_keys():
    """format() should be robust against partially populated logic_checks."""
    result = make_trust_result(logic_checks={})
    f = ResponseFormatter()
    # Should not raise
    output = f.format(result)
    assert result.verified_answer in output


def test_format_answer_no_citations_no_crash():
    """Format full output with no citations and low confidence — should not raise."""
    result = make_trust_result(
        confidence_score=10.0,
        confidence_label="Low",
        citations=[],
        corrections_made=False,
        correction_notes=[],
        logic_checks={},
        cross_doc_discrepancies=[],
    )
    f = ResponseFormatter()
    output = f.format(result)
    assert "No source documents" in output
