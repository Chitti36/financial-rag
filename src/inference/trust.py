"""
trust.py — Phase 3 Trust Layer

Post-processes AgentResult through 8 verification steps before presenting
the answer to the user.

Steps:
  1. Multi-Query Verification     — reliability via query paraphrasing
  2. Fact Re-extraction           — ground-truth check against source chunks
  3. Math Validation              — recalculate numeric claims
  4. Sanity Checks                — domain-rule validation (no LLM)
  5. Contradiction Detection      — LLM scan for internal inconsistencies
  6. Cross-Document Validation    — 10-K vs 10-Q figure consistency
  7. Confidence Scorer            — weighted composite score (no LLM)
  8. Citation Generator           — structured citations with exact quotes

Does NOT re-run the full agent. Only calls tools.search_financial_docs(),
tools.fetch_chunk_text(), tools.extract_number(), tools.calculate(),
and the OpenAI client directly for LLM steps.
"""

import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from openai import OpenAI

from src.inference.agent import AgentResult
from src.inference.tools import FinancialTools

logger = logging.getLogger(__name__)

CURRENT_YEAR = datetime.now().year

PCT_PATTERN = re.compile(r"(-?\d+\.?\d*)\s*%")
YEAR_PATTERN = re.compile(r"\b(20\d{2})\b")
DOLLAR_PATTERN = re.compile(
    r"(-?\s*\$?\s*[\d,]+\.?\d*)\s*(billion|million|thousand|B|M|K)?",
    re.IGNORECASE,
)
NUMBER_PATTERN = re.compile(
    r"\$?([\d,]+\.?\d*)\s*(billion|million|thousand|B|M|K|%)?",
    re.IGNORECASE,
)
DIRECTION_PATTERN = re.compile(
    r"(increased?|decreased?|grew|grew by|declined?|changed?|up|down)\s+(?:by\s+)?(-?\d+\.?\d*)\s*%",
    re.IGNORECASE,
)


@dataclass
class TrustResult:
    """Structured verification result from TrustLayer.verify()."""
    verified_answer: str
    original_answer: str
    confidence_score: float        # 0.0–100.0
    confidence_label: str          # "High" (>=70), "Medium" (>=40), "Low" (<40)
    corrections_made: bool
    correction_notes: list         # list[str] — what was changed and why
    logic_checks: dict             # results of each check step
    citations: list                # list[dict] — structured citations
    multi_query_reliability: float  # 0.0–1.0
    contradictions_found: bool
    cross_doc_discrepancies: list  # list[dict]


class TrustLayer:
    """
    Verifies and enriches an AgentResult through 8 sequential steps.

    Usage:
        tools = FinancialTools(client, chroma_dir)
        trust = TrustLayer(client, tools)
        trust_result = trust.verify(agent_result)
    """

    def __init__(self, openai_client: OpenAI, tools: FinancialTools):
        self.client = openai_client
        self.tools = tools

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def verify(self, result: AgentResult) -> TrustResult:
        """
        Orchestrates all 8 verification steps.

        Steps 1–3, 6: gated by has_chunks (skipped if no chunks retrieved).
        Steps 4–5: always run (operate on answer text alone).
        Steps 7–8: always run.
        """
        answer = result.answer
        query = result.query
        chunks_used = result.chunks_used or []
        filters = result.filters

        logic_checks: dict = {}
        correction_notes: list = []
        corrections_made = False
        current_answer = answer

        has_chunks = bool(chunks_used)

        # Step 1: Multi-Query Verification
        if has_chunks:
            reliability, consensus_chunks = self._multi_query_verification(
                query, chunks_used, filters
            )
            logic_checks["multi_query"] = {
                "reliability": reliability,
                "consensus_chunk_count": len(consensus_chunks),
            }
        else:
            reliability = 0.0
            logic_checks["multi_query"] = {"skipped": "no chunks used"}

        # Step 2: Fact Re-extraction
        if has_chunks:
            current_answer, new_notes, made_corrections = self._fact_reextraction(
                current_answer, chunks_used
            )
            correction_notes.extend(new_notes)
            corrections_made = corrections_made or made_corrections
            logic_checks["fact_reextraction"] = {
                "corrections_made": made_corrections,
                "notes": new_notes,
            }
        else:
            logic_checks["fact_reextraction"] = {"skipped": "no chunks used"}

        # Step 3: Math Validation
        if has_chunks:
            math_valid, math_notes = self._math_validation(current_answer, chunks_used)
            logic_checks["math_validation"] = {
                "all_valid": math_valid,
                "notes": math_notes,
            }
            logic_checks["math_valid"] = math_valid
        else:
            logic_checks["math_validation"] = {"skipped": "no chunks used"}
            logic_checks["math_valid"] = True

        # Step 4: Sanity Checks (always runs — no LLM)
        sane, sanity_violations = self._sanity_checks(current_answer, chunks_used)
        logic_checks["sanity_checks"] = {
            "passed": sane,
            "violations": sanity_violations,
        }
        logic_checks["sanity_checks_passed"] = sane

        # Step 5: Contradiction Detection (always runs)
        contradiction_found, current_answer = self._contradiction_detection(current_answer)
        if contradiction_found:
            correction_notes.append(
                "Auto-corrected internal contradiction detected in the answer."
            )
            corrections_made = True
        logic_checks["contradiction_detection"] = {"found": contradiction_found}
        logic_checks["contradictions_found"] = contradiction_found

        # Step 6: Cross-Document Validation
        if has_chunks:
            discrepancies = self._cross_document_validation(chunks_used)
            logic_checks["cross_doc_validation"] = {"discrepancies": discrepancies}
            logic_checks["cross_doc_discrepancies_found"] = bool(discrepancies)
        else:
            discrepancies = []
            logic_checks["cross_doc_validation"] = {"skipped": "no chunks used"}
            logic_checks["cross_doc_discrepancies_found"] = False

        # Detect specificity for scorer
        logic_checks["has_specific_numbers"] = bool(re.search(r"\d", current_answer))

        # Step 7: Confidence Scorer (no LLM)
        confidence_score, confidence_label = self._confidence_scorer(
            chunks_used, reliability, logic_checks
        )

        # Step 8: Citation Generator
        citations = self._citation_generator(current_answer, chunks_used)

        return TrustResult(
            verified_answer=current_answer,
            original_answer=answer,
            confidence_score=confidence_score,
            confidence_label=confidence_label,
            corrections_made=corrections_made,
            correction_notes=correction_notes,
            logic_checks=logic_checks,
            citations=citations,
            multi_query_reliability=reliability,
            contradictions_found=contradiction_found,
            cross_doc_discrepancies=discrepancies,
        )

    # ------------------------------------------------------------------
    # Step 1: Multi-Query Verification
    # ------------------------------------------------------------------

    def _multi_query_verification(
        self, query: str, chunks_used: list, filters: dict | None
    ) -> tuple:
        """
        Generates 3 paraphrases, re-searches with each, computes
        reliability as fraction of original chunks that appear in 2+
        of the 4 total searches.

        Returns (reliability: float 0-1, consensus_chunks: list[dict]).
        """
        if not chunks_used:
            return (0.0, [])

        original_ids = {c.get("chunk_id") for c in chunks_used if c.get("chunk_id")}

        # Generate paraphrases
        paraphrases = self._generate_paraphrases(query)

        # Collect chunk_ids from each paraphrase search
        all_search_id_sets = [original_ids]
        for paraphrase in paraphrases:
            try:
                results = self.tools.search_financial_docs(paraphrase, filters=filters, k=5)
                ids = {r.get("chunk_id") for r in results if r.get("chunk_id")}
                all_search_id_sets.append(ids)
            except Exception as e:
                logger.warning(f"Paraphrase search failed: {e}")

        # Count appearances per chunk_id
        appearance_count: dict = defaultdict(int)
        for id_set in all_search_id_sets:
            for cid in id_set:
                appearance_count[cid] += 1

        # Consensus = appears in 2+ searches
        consensus_ids = {cid for cid, count in appearance_count.items() if count >= 2}

        reliability = min(len(consensus_ids) / max(len(original_ids), 1), 1.0)
        consensus_chunks = [c for c in chunks_used if c.get("chunk_id") in consensus_ids]

        logger.info(
            f"Multi-query: {len(all_search_id_sets)} searches, "
            f"{len(consensus_ids)} consensus chunks, reliability={reliability:.2f}"
        )
        return (reliability, consensus_chunks)

    def _generate_paraphrases(self, query: str) -> list:
        """Returns 3 paraphrased versions of query, or [] on failure."""
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Generate 3 paraphrased versions of this financial query. "
                            "Return ONLY a JSON array of 3 strings, no explanation.\n\n"
                            f"Query: {query}"
                        ),
                    }
                ],
                max_tokens=200,
            )
            content = response.choices[0].message.content.strip()
            paraphrases = json.loads(content)
            if isinstance(paraphrases, list):
                return [str(p) for p in paraphrases[:3]]
        except Exception as e:
            logger.warning(f"Paraphrase generation failed: {e}")
        return []

    # ------------------------------------------------------------------
    # Step 2: Fact Re-extraction
    # ------------------------------------------------------------------

    def _fact_reextraction(
        self, answer: str, chunks_used: list
    ) -> tuple:
        """
        Extracts numeric facts from the answer, re-extracts them from
        source chunks, and corrects mismatches (> 0.5% tolerance).

        Returns (answer: str, correction_notes: list[str], corrections_made: bool).
        """
        if not chunks_used:
            return (answer, [], False)

        claimed_facts = self._extract_claimed_facts(answer)
        if not claimed_facts:
            return (answer, [], False)

        mismatches = []
        for fact in claimed_facts:
            chunk = self._find_best_chunk(fact, chunks_used)
            if not chunk:
                continue

            fetch_result = self.tools.fetch_chunk_text(chunk["chunk_id"])
            if "error" in fetch_result:
                continue

            extract_result = self.tools.extract_number(
                fetch_result["chunk_text"], fact.get("context", fact.get("entity", ""))
            )
            if "error" in extract_result:
                continue

            try:
                claimed_val = float(str(fact.get("value", "0")).replace(",", ""))
                reextracted_val = extract_result["value"]
                delta = abs(claimed_val - reextracted_val) / max(abs(reextracted_val), 1e-9)
                if delta > 0.005:
                    mismatches.append({
                        "fact": fact,
                        "claimed": claimed_val,
                        "reextracted": reextracted_val,
                        "unit": extract_result.get("unit", ""),
                    })
            except (ValueError, TypeError):
                continue

        if not mismatches:
            return (answer, [], False)

        # Correct the answer
        correction_context = "\n".join(
            f"- Claimed {m['fact'].get('entity', '')} "
            f"{m['fact'].get('context', '')} = {m['claimed']}, "
            f"but source says {m['reextracted']} {m['unit']}"
            for m in mismatches
        )
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Revise this financial answer to correct the following factual errors. "
                            "Return ONLY the corrected answer text.\n\n"
                            f"Errors:\n{correction_context}\n\n"
                            f"Original answer:\n{answer}"
                        ),
                    }
                ],
                max_tokens=500,
            )
            corrected = response.choices[0].message.content.strip()
        except Exception as e:
            logger.warning(f"Fact correction LLM call failed: {e}")
            return (answer, [], False)

        notes = [
            f"Corrected {m['fact'].get('entity', 'value')}: "
            f"{m['claimed']} → {m['reextracted']} {m['unit']}"
            for m in mismatches
        ]
        return (corrected, notes, True)

    def _extract_claimed_facts(self, answer: str) -> list:
        """Uses GPT-4o to extract numeric facts from the answer as structured JSON."""
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Extract all numeric facts claimed in this financial answer. "
                            "Return ONLY a JSON array where each item is: "
                            '{"value": "394328", "unit": "million", '
                            '"entity": "Apple", "context": "revenue FY2022"}.\n\n'
                            f"Answer:\n{answer}"
                        ),
                    }
                ],
                max_tokens=300,
            )
            content = response.choices[0].message.content.strip()
            facts = json.loads(content)
            return facts if isinstance(facts, list) else []
        except Exception as e:
            logger.warning(f"Fact extraction failed: {e}")
            return []

    def _find_best_chunk(self, fact: dict, chunks_used: list) -> dict | None:
        """
        Finds the chunk most likely to contain a given fact by matching
        entity and context against chunk_summary strings.
        """
        entity = fact.get("entity", "").lower()
        context = fact.get("context", "").lower()

        best = None
        best_score = 0
        for chunk in chunks_used:
            summary = chunk.get("chunk_summary", "").lower()
            score = 0
            if entity and entity in summary:
                score += 1
            if context:
                for word in context.split():
                    if len(word) > 3 and word in summary:
                        score += 1
            if score > best_score:
                best_score = score
                best = chunk

        return best if best_score > 0 else (chunks_used[0] if chunks_used else None)

    # ------------------------------------------------------------------
    # Step 3: Math Validation
    # ------------------------------------------------------------------

    def _math_validation(self, answer: str, chunks_used: list) -> tuple:
        """
        Finds percentage claims in the answer and attempts to verify them
        by finding source values in chunk summaries and recalculating.

        Returns (all_valid: bool, math_error_notes: list[str]).
        Marks "skipped" (not failed) when operands cannot be determined.
        """
        matches = DIRECTION_PATTERN.findall(answer)
        if not matches:
            return (True, [])

        math_errors = []
        for direction, pct_str in matches:
            try:
                claimed_pct = float(pct_str)
            except ValueError:
                continue

            # Try to find two numeric values from chunk summaries
            all_numbers = []
            for chunk in chunks_used:
                summary = chunk.get("chunk_summary", "")
                nums = NUMBER_PATTERN.findall(summary)
                for num_str, unit in nums:
                    try:
                        val = float(num_str.replace(",", ""))
                        all_numbers.append(val)
                    except ValueError:
                        continue

            if len(all_numbers) < 2:
                logger.debug(f"Math validation: skipped for '{pct_str}%' — insufficient source values")
                continue

            # Use the two largest values as new/old (heuristic)
            all_numbers_sorted = sorted(set(all_numbers), reverse=True)
            new_val, old_val = all_numbers_sorted[0], all_numbers_sorted[1]

            if old_val == 0:
                continue

            calc_result = self.tools.calculate(f"({new_val} - {old_val}) / {old_val} * 100")
            if "error" in calc_result:
                continue

            recalculated = calc_result["result"]
            delta = abs(claimed_pct - recalculated)

            if delta > 0.5:
                note = (
                    f"Math check: claimed {claimed_pct:.1f}%, "
                    f"recalculated {recalculated:.1f}% (delta {delta:.2f}pp)"
                )
                logger.warning(note)
                math_errors.append(note)

        return (len(math_errors) == 0, math_errors)

    # ------------------------------------------------------------------
    # Step 4: Sanity Checks
    # ------------------------------------------------------------------

    def _sanity_checks(self, answer: str, chunks_used: list) -> tuple:
        """
        Pure algorithmic checks — no LLM calls.

        1. Revenue values must be > 0
        2. Growth rates must be within [-90%, +500%]
        3. Years mentioned must not be in the future relative to CURRENT_YEAR

        Returns (all_passed: bool, violations: list[str]).
        """
        violations = []

        # 1. Check for negative revenue / dollar values
        negative_value_pattern = re.compile(
            r"(revenue|net sales|total sales)[^.]*?-\s*\$?\s*[\d,]+",
            re.IGNORECASE,
        )
        if negative_value_pattern.search(answer):
            violations.append("Revenue or net sales appears to be negative — sanity check failed.")

        # 2. Growth rate bounds
        for pct_match in PCT_PATTERN.finditer(answer):
            try:
                pct = float(pct_match.group(1))
                if pct < -90 or pct > 500:
                    violations.append(
                        f"Growth rate {pct:.1f}% is outside the expected range [-90%, +500%]."
                    )
            except ValueError:
                continue

        # 3. Future year check
        doc_years = []
        for chunk in chunks_used:
            try:
                doc_years.append(int(chunk.get("year", 0)))
            except (ValueError, TypeError):
                continue

        for year_match in YEAR_PATTERN.finditer(answer):
            try:
                year = int(year_match.group(1))
                if year > CURRENT_YEAR:
                    violations.append(
                        f"Year {year} mentioned in answer is in the future (current year: {CURRENT_YEAR})."
                    )
            except ValueError:
                continue

        return (len(violations) == 0, violations)

    # ------------------------------------------------------------------
    # Step 5: Contradiction Detection
    # ------------------------------------------------------------------

    def _contradiction_detection(self, answer: str) -> tuple:
        """
        Uses GPT-4o to detect internal contradictions (e.g., numbers show
        decrease but text says "increased"). If found, auto-corrects.

        Returns (contradiction_found: bool, corrected_or_original_answer: str).
        """
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Analyze this financial answer for factual contradictions — "
                            "for example, if numbers show a decrease but text says 'increased', "
                            "or if two figures are logically inconsistent.\n\n"
                            "First line: YES or NO (contradiction found).\n"
                            "Second line onward: brief explanation if YES, or 'None' if NO.\n\n"
                            f"Answer:\n{answer}"
                        ),
                    }
                ],
                max_tokens=150,
            )
            content = response.choices[0].message.content.strip()
            first_line = content.split("\n")[0].strip().upper()
            found = first_line.startswith("YES")
        except Exception as e:
            logger.warning(f"Contradiction detection failed: {e}")
            return (False, answer)

        if not found:
            return (False, answer)

        # Auto-correct
        try:
            fix_response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "The following financial answer contains a factual contradiction. "
                            "Correct it so that numbers and words are fully consistent. "
                            "Return ONLY the corrected answer text.\n\n"
                            f"Answer:\n{answer}"
                        ),
                    }
                ],
                max_tokens=500,
            )
            corrected = fix_response.choices[0].message.content.strip()
            logger.info("Contradiction auto-corrected.")
            return (True, corrected)
        except Exception as e:
            logger.warning(f"Contradiction auto-correction failed: {e}")
            return (True, answer)

    # ------------------------------------------------------------------
    # Step 6: Cross-Document Validation
    # ------------------------------------------------------------------

    def _cross_document_validation(self, chunks_used: list) -> list:
        """
        If chunks from both 10-K and 10-Q for the same (company, year) are present,
        compare numeric values in their summaries. Flag discrepancies > 1%.

        Returns list of discrepancy dicts.
        """
        groups: dict = defaultdict(list)
        for chunk in chunks_used:
            key = (chunk.get("company", ""), chunk.get("year", ""))
            groups[key].append(chunk)

        discrepancies = []
        for (company, year), group_chunks in groups.items():
            doc_types = {c.get("doc_type") for c in group_chunks}
            if not ("10K" in doc_types and "10Q" in doc_types):
                continue

            ten_k = [c for c in group_chunks if c.get("doc_type") == "10K"]
            ten_q = [c for c in group_chunks if c.get("doc_type") == "10Q"]

            for k_chunk in ten_k:
                for q_chunk in ten_q:
                    k_nums = self._extract_numbers_from_summary(k_chunk.get("chunk_summary", ""))
                    q_nums = self._extract_numbers_from_summary(q_chunk.get("chunk_summary", ""))

                    for k_val in k_nums:
                        for q_val in q_nums:
                            if k_val == 0 or q_val == 0:
                                continue
                            delta = abs(k_val - q_val) / max(abs(k_val), 1e-9)
                            if delta > 0.01:
                                discrepancies.append({
                                    "chunk_id_10k": k_chunk.get("chunk_id"),
                                    "chunk_id_10q": q_chunk.get("chunk_id"),
                                    "value_10k": k_val,
                                    "value_10q": q_val,
                                    "delta_pct": round(delta * 100, 2),
                                    "company": company,
                                    "year": year,
                                })

        return discrepancies

    def _extract_numbers_from_summary(self, summary: str) -> list:
        """Extracts all numeric values (as floats) from a summary string."""
        values = []
        for num_str, unit in NUMBER_PATTERN.findall(summary):
            try:
                val = float(num_str.replace(",", ""))
                # Normalize to millions for comparison
                unit_lower = unit.lower()
                if unit_lower in ("b", "billion"):
                    val *= 1000
                elif unit_lower in ("k", "thousand"):
                    val /= 1000
                values.append(val)
            except ValueError:
                continue
        return values

    # ------------------------------------------------------------------
    # Step 7: Confidence Scorer
    # ------------------------------------------------------------------

    def _confidence_scorer(
        self, chunks_used: list, reliability: float, logic_checks: dict
    ) -> tuple:
        """
        Weighted confidence score from CLAUDE.md formula.
        No LLM calls.

        Returns (confidence_score: float 0-100, confidence_label: str).
        """
        if not chunks_used:
            return (0.0, "Low")

        # Component 1: avg similarity score × 0.40
        scores = [c.get("score", 0.0) for c in chunks_used]
        avg_score = sum(scores) / len(scores) if scores else 0.0
        c1 = avg_score * 0.40

        # Component 2: number of sources × 0.25
        n = len(chunks_used)
        if n >= 3:
            sources_bonus = 0.25
        elif n == 2:
            sources_bonus = 0.20
        else:
            sources_bonus = 0.10
        c2 = sources_bonus

        # Component 3: source quality × 0.20 (10-K=1.0, 10-Q=0.8, other=0.6)
        quality_map = {"10K": 1.0, "10Q": 0.8}
        qualities = [quality_map.get(c.get("doc_type", ""), 0.6) for c in chunks_used]
        avg_quality = sum(qualities) / len(qualities) if qualities else 0.6
        c3 = avg_quality * 0.20

        # Component 4: specificity × 0.10
        has_numbers = logic_checks.get("has_specific_numbers", False)
        c4 = (1.0 if has_numbers else 0.5) * 0.10

        # Component 5: logic checks bonus × 0.05
        check_results = [
            logic_checks.get("sanity_checks_passed", True),
            logic_checks.get("math_valid", True),
            not logic_checks.get("contradictions_found", False),
            not logic_checks.get("cross_doc_discrepancies_found", False),
        ]
        pass_ratio = sum(check_results) / len(check_results)
        c5 = (1.0 if pass_ratio == 1.0 else 0.5) * 0.05

        raw = c1 + c2 + c3 + c4 + c5
        confidence_score = round(min(raw * 100, 100.0), 1)

        if confidence_score >= 70:
            label = "High"
        elif confidence_score >= 40:
            label = "Medium"
        else:
            label = "Low"

        logger.info(
            f"Confidence: {confidence_score:.1f}% ({label}) | "
            f"c1={c1:.3f} c2={c2:.3f} c3={c3:.3f} c4={c4:.3f} c5={c5:.3f}"
        )
        return (confidence_score, label)

    # ------------------------------------------------------------------
    # Step 8: Citation Generator
    # ------------------------------------------------------------------

    def _citation_generator(self, answer: str, chunks_used: list) -> list:
        """
        Generates structured citations for the chunks used.
        Batches up to 5 chunks into one GPT-4o call for quote extraction.

        Each citation dict: {document, page, section, chunk_id, quote, score}
        """
        if not chunks_used:
            return []

        cite_chunks = chunks_used[:5]
        extra_chunks = chunks_used[5:]

        # Fetch full text for each chunk (needed for quote extraction)
        chunk_texts = {}
        for chunk in cite_chunks:
            cid = chunk.get("chunk_id", "")
            if not cid:
                continue
            fetch = self.tools.fetch_chunk_text(cid)
            chunk_texts[cid] = fetch.get("chunk_text", "")[:600] if "error" not in fetch else ""

        # Batch GPT-4o call to extract quotes
        quotes_by_id: dict = {}
        try:
            batch_input = json.dumps([
                {"chunk_id": c.get("chunk_id"), "chunk_text": chunk_texts.get(c.get("chunk_id"), "")}
                for c in cite_chunks
                if c.get("chunk_id")
            ])
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "For each chunk below, extract at most 1 sentence that directly "
                            "supports the answer. Return ONLY a JSON array where each item is "
                            '{"chunk_id": "...", "quote": "..."}.\n\n'
                            f"Answer to support (first 300 chars):\n{answer[:300]}\n\n"
                            f"Chunks:\n{batch_input}"
                        ),
                    }
                ],
                max_tokens=400,
            )
            content = response.choices[0].message.content.strip()
            raw_quotes = json.loads(content)
            if isinstance(raw_quotes, list):
                for item in raw_quotes:
                    if isinstance(item, dict) and item.get("chunk_id"):
                        quotes_by_id[item["chunk_id"]] = item.get("quote", "")
        except Exception as e:
            logger.warning(f"Citation quote extraction failed: {e}")

        # Build citation dicts
        citations = []
        for chunk in cite_chunks:
            cid = chunk.get("chunk_id", "")
            citations.append({
                "document": (
                    f"{chunk.get('company', '')} {chunk.get('doc_type', '')} "
                    f"{chunk.get('year', '')}"
                ).strip(),
                "page": chunk.get("page", "unknown"),
                "section": chunk.get("section", ""),
                "chunk_id": cid,
                "quote": quotes_by_id.get(cid, ""),
                "score": chunk.get("score", 0.0),
            })

        # Chunks beyond 5 — include with empty quote
        for chunk in extra_chunks:
            citations.append({
                "document": (
                    f"{chunk.get('company', '')} {chunk.get('doc_type', '')} "
                    f"{chunk.get('year', '')}"
                ).strip(),
                "page": chunk.get("page", "unknown"),
                "section": chunk.get("section", ""),
                "chunk_id": chunk.get("chunk_id", ""),
                "quote": "",
                "score": chunk.get("score", 0.0),
            })

        return citations
