"""
app.py — Financial RAG System — Streamlit UI

Run:
    streamlit run app.py
"""

import json
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Financial RAG",
    page_icon="📊",
    layout="wide",
)

# ── Lazy imports (only after page config) ─────────────────────────────────────
@st.cache_resource(show_spinner="Loading models...")
def load_components():
    """Load OpenAI client + agent + trust layer once, cache for the session."""
    from openai import OpenAI
    from src.inference.agent import FinancialAgent
    from src.inference.formatter import ResponseFormatter
    from src.inference.tools import FinancialTools
    from src.inference.trust import TrustLayer

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None, None, None, None

    chroma_dir = Path(__file__).parent / "vectorstore"
    if not chroma_dir.exists():
        return None, None, None, None

    client = OpenAI(api_key=api_key)
    agent = FinancialAgent(client, chroma_dir)
    tools = FinancialTools(client, chroma_dir)
    trust = TrustLayer(client, tools)
    formatter = ResponseFormatter()
    return agent, trust, formatter, True


# ── Helpers ────────────────────────────────────────────────────────────────────

BADGE = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}
LABEL_COLOR = {"High": "green", "Medium": "orange", "Low": "red"}


def build_filters(company, year, doc_type):
    f = {}
    if company:
        f["company"] = company.upper().strip()
    if year:
        f["year"] = str(year).strip()
    if doc_type and doc_type != "Any":
        f["doc_type"] = doc_type
    return f or None


def render_result(trust_result):
    """Render a TrustResult in Streamlit."""
    label = trust_result.confidence_label
    score = trust_result.confidence_score

    # ── Confidence banner ────────────────────────────────────────
    color = LABEL_COLOR.get(label, "gray")
    badge = BADGE.get(label, "⚪")
    st.markdown(
        f"""
        <div style="background:#1e1e2e;padding:12px 18px;border-radius:8px;
                    border-left:5px solid {color};margin-bottom:12px;">
          <span style="font-size:1.4em;">{badge}</span>
          <strong style="color:{color};font-size:1.1em;margin-left:8px;">
            {label} Confidence — {score:.1f}%
          </strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Answer ───────────────────────────────────────────────────
    if trust_result.corrections_made:
        st.info("ℹ️ This answer was auto-corrected by the Trust Layer.")
    st.markdown("### Answer")
    st.write(trust_result.verified_answer)

    # ── Verification details (collapsible) ───────────────────────
    with st.expander("🔍 Verification Details", expanded=False):
        lc = trust_result.logic_checks

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            ok = lc.get("sanity_checks_passed", True)
            st.metric("Sanity Checks", "✓ Pass" if ok else "✗ Fail")
        with col2:
            ok = lc.get("math_valid", True)
            st.metric("Math Validation", "✓ Pass" if ok else "✗ Fail")
        with col3:
            found = trust_result.contradictions_found
            st.metric("Contradictions", "None" if not found else "⚠️ Found")
        with col4:
            rel = trust_result.multi_query_reliability
            st.metric("Query Reliability", f"{rel:.0%}")

        # Sanity violations
        sanity = lc.get("sanity_checks", {})
        if not sanity.get("passed", True):
            st.warning("Sanity violations:")
            for v in sanity.get("violations", []):
                st.write(f"  • {v}")

        # Cross-doc discrepancies
        if trust_result.cross_doc_discrepancies:
            st.warning(f"{len(trust_result.cross_doc_discrepancies)} cross-document discrepancy(ies) found:")
            for d in trust_result.cross_doc_discrepancies[:3]:
                st.write(
                    f"  • {d.get('company')} {d.get('year')}: "
                    f"10-K={d.get('value_10k')} vs 10-Q={d.get('value_10q')} "
                    f"(Δ {d.get('delta_pct')}%)"
                )

        # Correction notes
        if trust_result.correction_notes:
            st.warning("Corrections made:")
            for note in trust_result.correction_notes:
                st.write(f"  • {note}")

    # ── Citations ────────────────────────────────────────────────
    if trust_result.citations:
        with st.expander(f"📚 Sources ({len(trust_result.citations)})", expanded=True):
            for i, cite in enumerate(trust_result.citations, 1):
                doc = cite.get("document", "Unknown")
                page = cite.get("page", "?")
                section = cite.get("section", "")
                quote = cite.get("quote", "")
                score_val = cite.get("score", 0.0)

                header = f"**[{i}] {doc}**"
                if page and page != "unknown":
                    header += f", p. {page}"
                if section:
                    header += f" — {section}"
                header += f"  `score: {score_val:.3f}`"

                st.markdown(header)
                if quote:
                    st.markdown(f"> {quote}")
                st.divider()
    else:
        st.warning(
            "⚠️ No source documents were retrieved. "
            "Make sure PDFs are ingested and the vectorstore exists."
        )

    # ── Low confidence warning ───────────────────────────────────
    if score < 40:
        st.error(
            "❌ LOW CONFIDENCE: This answer has a confidence score below 40%. "
            "Please verify independently before relying on this information."
        )
    elif score < 70:
        st.warning(
            "⚠️ MEDIUM CONFIDENCE: Consider reviewing the cited sources directly "
            "for critical decisions."
        )


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("📊 Financial RAG")
    st.caption("SEC Filing Q&A with Trust Verification")
    st.divider()

    st.subheader("Filters (optional)")
    company_input = st.text_input("Company ticker", placeholder="e.g. AAPL")
    year_input = st.text_input("Fiscal year", placeholder="e.g. 2022")
    doc_type_input = st.selectbox(
        "Document type", ["Any", "10K", "10Q", "EARNINGS", "8K"]
    )

    st.divider()
    st.subheader("Options")
    skip_trust = st.checkbox("Skip Trust Layer (faster)", value=False)
    show_json = st.checkbox("Show raw JSON output", value=False)

    st.divider()
    st.caption("**Setup checklist:**")
    api_ok = bool(os.environ.get("OPENAI_API_KEY"))
    vs_ok = (Path(__file__).parent / "vectorstore").exists()
    st.write("✅ API key set" if api_ok else "❌ OPENAI_API_KEY missing")
    st.write("✅ Vectorstore found" if vs_ok else "❌ Vectorstore not found — run ingestion first")


# ── Main area ──────────────────────────────────────────────────────────────────

st.title("📊 Financial Document Q&A")
st.caption("Ask questions about SEC filings — answers are verified by the Trust Layer.")

# Query input
query = st.text_area(
    "Your question",
    placeholder="What was Apple's total revenue in FY2022?",
    height=80,
)

run_btn = st.button("Ask", type="primary", use_container_width=True)

# ── Session history ────────────────────────────────────────────────────────────

if "history" not in st.session_state:
    st.session_state.history = []

# ── Run query ──────────────────────────────────────────────────────────────────

if run_btn and query.strip():
    if not api_ok:
        st.error("OPENAI_API_KEY is not set. Add it to your .env file.")
    elif not vs_ok:
        st.error(
            "Vectorstore not found. Run ingestion first:\n"
            "```\npython src/ingestion/run.py --input data/raw_pdfs/\n```"
        )
    else:
        agent, trust, formatter, ready = load_components()

        filters = build_filters(company_input, year_input, doc_type_input)

        with st.spinner("Thinking..."):
            try:
                from src.inference.agent import MaxIterationsError

                agent_result = agent.run(query.strip(), filters=filters)

                if skip_trust:
                    # Show raw agent answer
                    st.markdown("### Answer (unverified)")
                    st.write(agent_result.answer)
                    st.caption(f"Sources: {len(agent_result.chunks_used)} chunk(s) retrieved")
                    st.session_state.history.append({
                        "query": query.strip(),
                        "answer": agent_result.answer,
                        "confidence": "N/A (trust skipped)",
                    })
                else:
                    trust_result = trust.verify(agent_result)
                    render_result(trust_result)

                    if show_json:
                        with st.expander("Raw JSON"):
                            st.json(formatter.format_json(trust_result))

                    st.session_state.history.append({
                        "query": query.strip(),
                        "answer": trust_result.verified_answer,
                        "confidence": f"{trust_result.confidence_score:.1f}% ({trust_result.confidence_label})",
                    })

            except MaxIterationsError as e:
                st.error(f"Agent hit iteration limit: {e}")
            except Exception as e:
                st.error(f"Error: {e}")

# ── Query history ──────────────────────────────────────────────────────────────

if st.session_state.history:
    st.divider()
    st.subheader("Session History")
    for i, entry in enumerate(reversed(st.session_state.history), 1):
        with st.expander(f"[{i}] {entry['query'][:80]}"):
            st.write(entry["answer"])
            st.caption(f"Confidence: {entry['confidence']}")
