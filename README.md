# Financial Document RAG System

A Retrieval-Augmented Generation (RAG) system for querying SEC filings (10-K, 10-Q, 8-K, Earnings Reports) with built-in hallucination prevention.

## What it does

1. **Ingests** PDF financial documents → chunks → stores in ChromaDB
2. **Answers** natural language questions using a ReAct agent (GPT-4o + 4 tools)
3. **Verifies** every answer through an 8-step Trust Layer (fact-checking, math validation, contradiction detection, confidence scoring)
4. **Formats** the output with confidence badges, citations, and source quotes

---

## Setup

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd financial-rag
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your OpenAI API key

```bash
cp .env.example .env
```

Open `.env` and fill in:
```
OPENAI_API_KEY=sk-...your-key-here...
```

### 4. Add your PDFs

Put your financial PDF files in `data/raw_pdfs/`.

Name them using this format for best results:
```
AAPL_10K_2022.pdf
MSFT_10Q_2023.pdf
TSLA_EARNINGS_2022.pdf
```

### 5. Ingest PDFs

```bash
python src/ingestion/run.py --input data/raw_pdfs/
```

This converts PDFs → markdown → chunks → embeddings → ChromaDB vectorstore.

---

## Usage

### Web UI (Streamlit)

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`

### Command line

```bash
python main.py --query "What was Apple's revenue in FY2022?"

# With filters
python main.py --query "Net income?" --company AAPL --year 2022 --doc_type 10K

# Machine-readable JSON output
python main.py --query "..." --json

# Skip trust layer (faster)
python main.py --query "..." --no-trust
```

---

## Project Structure

```
financial-rag/
├── app.py                      # Streamlit web UI
├── main.py                     # CLI entry point
├── requirements.txt
├── .env.example                # Copy to .env and add your API key
│
├── data/
│   └── raw_pdfs/               # Put your PDFs here
│
├── vectorstore/                # Auto-created by ingestion
│
├── src/
│   ├── ingestion/              # Phase 1 — PDF → ChromaDB
│   │   ├── pdf_converter.py    # PDF → Markdown (tables, images)
│   │   ├── chunker.py          # Markdown → chunks (500–800 tokens)
│   │   ├── metadata.py         # Filename parsing + keyword extraction
│   │   ├── embedder.py         # Embeddings → ChromaDB
│   │   └── run.py              # Ingestion CLI
│   │
│   └── inference/              # Phases 2–4 — Query → Answer
│       ├── tools.py            # 4 agent tools (search, fetch, extract, calculate)
│       ├── agent.py            # ReAct agent (GPT-4o tool calling loop)
│       ├── trust.py            # 8-step Trust Layer (anti-hallucination)
│       └── formatter.py        # Response formatting with confidence badges
│
└── tests/
    ├── test_phase1.py
    ├── test_phase2.py
    ├── test_phase3.py
    └── test_phase4.py
```

---

## Running Tests

```bash
# All unit tests (no API key needed)
pytest tests/ -v

# Integration tests (requires API key + ingested vectorstore)
pytest tests/ -v -m integration
```

---

## Requirements

- Python 3.10+
- OpenAI API key (GPT-4o access)
- PDFs of financial documents
