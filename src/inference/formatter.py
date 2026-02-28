"""
formatter.py — Phase 4 Response Formatter

Converts a TrustResult into clean, human-readable output with:
  - Confidence badge (✅ High / ⚠️ Medium / ❌ Low)
  - Verified answer text
  - Metadata block (confidence %, correction flags, check results)
  - Citations block (📚 Sources) with document/page/section/quote
  - Uncertainty warning when confidence is low or no chunks were found

Usage:
    formatter = ResponseFormatter()
    output = formatter.format(trust_result)
    print(output)
"""

from src.inference.trust import TrustResult

# Confidence thresholds match CLAUDE.md spec
HIGH_THRESHOLD = 70.0
MEDIUM_THRESHOLD = 40.0


class ResponseFormatter:
    """
    Formats a TrustResult into a structured plain-text string for display.

    All output is plain-text with Unicode symbols for visual hierarchy.
    """

    def format(self, result: TrustResult) -> str:
        """
        Produces the full formatted response string.

        Sections:
          1. Header with confidence badge
          2. Answer body
          3. Metadata block
          4. Citations block
          5. Uncertainty warning (if applicable)
        """
        sections = []

        sections.append(self._format_header(result))
        sections.append(self._format_answer(result))
        sections.append(self._format_metadata(result))

        citations_block = self._format_citations(result)
        if citations_block:
            sections.append(citations_block)

        warning = self._format_uncertainty_warning(result)
        if warning:
            sections.append(warning)

        return "\n\n".join(sections)

    # ------------------------------------------------------------------
    # Section builders
    # ------------------------------------------------------------------

    def _format_header(self, result: TrustResult) -> str:
        """Returns the one-line confidence badge header."""
        badge = self._confidence_badge(result.confidence_label)
        score = result.confidence_score
        return f"{badge}  Confidence: {score:.1f}% ({result.confidence_label})"

    def _format_answer(self, result: TrustResult) -> str:
        """Returns the verified answer, noting if it was auto-corrected."""
        lines = []
        if result.corrections_made:
            lines.append("[Note: This answer was auto-corrected by the Trust Layer.]")
        lines.append(result.verified_answer)
        return "\n".join(lines)

    def _format_metadata(self, result: TrustResult) -> str:
        """Returns the metadata block with verification check results."""
        lines = ["── Verification Details ──"]

        # Correction status
        if result.corrections_made:
            lines.append("  Self-Correction : YES")
            for note in result.correction_notes:
                lines.append(f"    • {note}")
        else:
            lines.append("  Self-Correction : No corrections needed")

        # Multi-query reliability
        rel = result.multi_query_reliability
        lines.append(f"  Query Reliability: {rel:.0%}")

        # Individual logic checks
        lc = result.logic_checks

        sanity = lc.get("sanity_checks", {})
        sanity_ok = sanity.get("passed", True)
        sanity_str = "✓ Passed" if sanity_ok else "✗ Failed"
        lines.append(f"  Sanity Checks   : {sanity_str}")
        if not sanity_ok:
            for v in sanity.get("violations", []):
                lines.append(f"    • {v}")

        math = lc.get("math_validation", {})
        if "skipped" in math:
            lines.append("  Math Validation : — (no chunks retrieved)")
        else:
            math_ok = math.get("all_valid", True)
            math_str = "✓ Passed" if math_ok else "✗ Issues found"
            lines.append(f"  Math Validation : {math_str}")
            if not math_ok:
                for n in math.get("notes", []):
                    lines.append(f"    • {n}")

        contradict = "YES" if result.contradictions_found else "No"
        lines.append(f"  Contradictions  : {contradict}")

        cross = result.cross_doc_discrepancies
        if cross:
            lines.append(f"  Cross-Doc Gaps  : {len(cross)} discrepancy(ies) found")
            for d in cross[:3]:  # show at most 3
                lines.append(
                    f"    • {d.get('company')} {d.get('year')}: "
                    f"10-K={d.get('value_10k')} vs 10-Q={d.get('value_10q')} "
                    f"(Δ {d.get('delta_pct')}%)"
                )
        else:
            lines.append("  Cross-Doc Gaps  : None detected")

        return "\n".join(lines)

    def _format_citations(self, result: TrustResult) -> str:
        """Returns the formatted citations block, or empty string if no citations."""
        if not result.citations:
            return ""

        lines = ["📚 Sources"]
        for i, cite in enumerate(result.citations, start=1):
            doc = cite.get("document", "Unknown")
            page = cite.get("page", "?")
            section = cite.get("section", "")
            quote = cite.get("quote", "")
            score = cite.get("score", 0.0)

            header = f"  [{i}] {doc}"
            if page and page != "unknown":
                header += f", p.{page}"
            if section:
                header += f" — {section}"
            header += f" (score: {score:.3f})"
            lines.append(header)

            if quote:
                lines.append(f'       "{quote}"')

        return "\n".join(lines)

    def _format_uncertainty_warning(self, result: TrustResult) -> str:
        """
        Returns a warning string in low-confidence or no-source situations.
        Returns empty string when confidence is sufficient.
        """
        if not result.citations:
            return (
                "⚠️  WARNING: No source documents were retrieved for this query.\n"
                "   The answer may not be grounded in any specific filing.\n"
                "   Please verify independently before relying on this information."
            )

        if result.confidence_score < MEDIUM_THRESHOLD:
            return (
                "⚠️  LOW CONFIDENCE: This answer has a confidence score below 40%.\n"
                "   It may be incomplete or not well-supported by the available documents.\n"
                "   Please verify independently before relying on this information."
            )

        if result.confidence_score < HIGH_THRESHOLD:
            return (
                "ℹ️  MEDIUM CONFIDENCE: This answer is moderately supported.\n"
                "   Consider reviewing the cited sources directly for critical decisions."
            )

        return ""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _confidence_badge(label: str) -> str:
        """Maps confidence label to Unicode badge symbol."""
        return {"High": "✅", "Medium": "⚠️", "Low": "❌"}.get(label, "❓")

    def format_json(self, result: TrustResult) -> dict:
        """
        Returns a structured dict representation suitable for API responses
        or JSON serialization.
        """
        return {
            "answer": result.verified_answer,
            "confidence": {
                "score": result.confidence_score,
                "label": result.confidence_label,
            },
            "corrections": {
                "made": result.corrections_made,
                "notes": result.correction_notes,
            },
            "checks": {
                "multi_query_reliability": result.multi_query_reliability,
                "contradictions_found": result.contradictions_found,
                "sanity_passed": result.logic_checks.get("sanity_checks_passed", True),
                "math_valid": result.logic_checks.get("math_valid", True),
                "cross_doc_discrepancies": result.cross_doc_discrepancies,
            },
            "citations": result.citations,
        }
