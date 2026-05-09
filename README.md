# sec-rag-agent

A multi-agent RAG system for cross-company SEC filing analysis. Ask questions across multiple 10-K filings simultaneously — the system retrieves relevant evidence in parallel, synthesizes an answer, and verifies it is grounded in the source documents using Self-RAG.

---

## What it does

Given a question like *"What are NVIDIA's main supply chain risks, and do AMD or Intel face the same risks?"*, the system:

1. Fans out parallel retrieval agents — one per company — querying a ChromaDB vector store built from SEC 10-K filings
2. Aggregates the retrieved evidence into a unified context
3. Generates an answer grounded in the filings using GPT-4o-mini
4. Verifies the answer per company using a GPT-4o critic (Self-RAG)
5. If any company's answer is ungrounded, rewrites the query using financial terminology and retries — up to a configurable limit

---

## Architecture

The graph is built with LangGraph. A planner fans out parallel retrieval branches — one per company — using the `Send` API. All branches write to shared state, which the aggregator collects before passing to the LLM. A separate critic model (GPT-4o) checks each company's claims independently to avoid confirmation bias. If retrieval fails, a query rewriter rephrases the question using filing-specific language and retries, up to twice.

The critic and generation models are intentionally different — a model verifying its own output tends to be lenient.

---

## Project structure

```
sec-rag-agent/
├── config.py                  # all configurable parameters
├── main.py                    # programmatic entry point
├── app.py                     # Streamlit web interface
├── ingestion/
│   ├── downloader.py          # downloads 10-K filings from SEC EDGAR
│   ├── parser.py              # extracts Item 1A and Item 7 sections
│   └── embedder.py            # chunks, embeds, stores in ChromaDB
├── agent/
│   ├── state.py               # AgentState definition
│   ├── nodes.py               # all LangGraph node functions
│   └── graph.py               # graph wiring and compilation
├── data/filings/              # raw EDGAR filings (gitignored)
└── vectorstore/               # ChromaDB persistence (gitignored)
```

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/your-username/sec-rag-agent.git
cd sec-rag-agent
```

**2. Create a virtual environment and install dependencies**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**3. Add your OpenAI API key**

Create a `.env` file in the project root:
```
api_key=your_openai_api_key_here
```

**4. Configure companies and year**

Edit `config.py` to set the companies, filing year, and filing type:
```python
COMPANIES = {
    "NVDA": "NVIDIA",
    "AMD": "AMD",
    "INTC": "Intel",
}
FILING_YEAR = 2023
```

**5. Launch the app**
```bash
streamlit run app.py
```

On first run, the app automatically downloads and embeds the configured filings. This may take a few minutes and will use OpenAI API credits for embeddings. Subsequent runs start instantly — ChromaDB persists to `vectorstore/`.

If you add a new company to `config.py`, just restart the app — it detects missing embeddings and processes only the new entries.

**6. Or run from the terminal**
```bash
python -m main
```

Or use programmatically:
```python
from main import run

result = run("What are NVIDIA's main supply chain risks?")
print(result["answer"])
print(result["verdict"])
```

---

## Example output

```
Q: What are NVIDIA's main supply chain risks?

A: NVIDIA's main supply chain risks include dependency on third-party
manufacturers such as TSMC for chip fabrication, exposure to geopolitical
tensions between the US and China, long lead times for wafer starts, and
limited ability to quickly shift production between suppliers...

Grounding verdicts:
  NVDA: GROUNDED — All claims are directly supported by the Risk Factors section.
  AMD: GROUNDED — AMD's retrieved context confirms similar foundry dependency risks.
  INTC: UNGROUNDED — Intel's context does not address TSMC dependency as Intel uses its own fabs.
```

---

## Limitations and further development

- **Chunking strategy** — fixed-size word windows are simple but imprecise. Section-aware chunking (splitting by paragraph or heading) would improve retrieval quality.
- **Embedding model** — `text-embedding-3-small` is a strong general-purpose model but a finance-specific embedding model would better capture domain terminology.
- **Single filing per company** — currently uses the most recent filing in the data folder. Multi-year analysis (trend detection across filings) is a natural extension.
- **10-Q support** — the system currently only supports annual 10-K filings. Supporting quarterly 10-Q filings would require separate section patterns and parsing logic for each filing type.
- **HyDE retrieval** — generating a hypothetical answer before embedding the query (Hypothetical Document Embeddings) would further improve retrieval precision on technical financial questions.
- **UI** — a basic Streamlit interface is included (`app.py`). A more polished UI with conversation history and citation highlighting would improve usability.

---

## Tech stack

| Component | Technology |
|---|---|
| Agent orchestration | LangGraph |
| LLM (generation) | GPT-4o-mini |
| LLM (critic) | GPT-4o |
| Embeddings | OpenAI text-embedding-3-small |
| Vector store | ChromaDB |
| Filing source | SEC EDGAR via sec-edgar-downloader |
| HTML parsing | BeautifulSoup4 |
