<div align="center">

# ◈ Self-Healing RAG

**Grounded answers with a visible recovery loop.**

Upload one or more PDFs, ask a question, and watch a LangGraph pipeline retrieve evidence, generate an answer, critique its own claims, and reformulate the search when the evidence is weak.

[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-1.39-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/) [![CI](https://github.com/ayush-s-tomar/self-healing-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/ayush-s-tomar/self-healing-rag/actions/workflows/ci.yml) [![LangGraph](https://img.shields.io/badge/LangGraph-cyclical%20workflow-1C3C3C)](https://www.langchain.com/langgraph) [![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

[**Live demo**](https://rag-critic-loop.streamlit.app/) · [Report a bug](https://github.com/ayush-s-tomar/self-healing-rag/issues)

</div>

---

## What makes it different

Most RAG demos stop after the first generated response. Self-Healing RAG adds a quality gate: the critic checks whether the answer is supported by retrieved context. If not, the system rewrites the search query and tries again. If the evidence remains insufficient, it returns a clear fallback instead of inventing an answer.

The app is designed as a small but credible product, not just a notebook demo:

- A dark, responsive workspace UI with a clear visual hierarchy and evidence-first answer view.
- Multi-PDF indexing with duplicate-source replacement and a live context inventory.
- A per-question retry budget, visible recovery trace, and source excerpts.
- Page-level citations, deduplicated evidence, and normalized relevance scores.
- Structured critic output with groundedness confidence and unsupported-claim warnings.
- Downloadable answer + evidence bundle for sharing or review.
- Provider-configurable model IDs, so model retirement is an environment change rather than a code rewrite.
- Local Chroma retrieval with no paid embedding API requirement.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> R[Retrieve evidence]
    R --> G[Generate answer]
    G --> C{Critic: grounded?}
    C -->|yes| A[Answer + evidence]
    C -->|no, retries left| F[Reformulate query]
    F --> R
    C -->|retry budget exhausted| X[Honest fallback]
```

## Run locally

```bash
git clone https://github.com/ayush-s-tomar/self-healing-rag.git
cd self-healing-rag/streamlit_app
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GROQ_API_KEY="your-key-here"
streamlit run app.py
```

The app opens at `http://localhost:8501`. Upload PDFs from the sidebar, index them, and ask a question from the workspace. Python 3.11 and 3.12 are supported; Python 3.14 is not currently supported by the pinned dependency set.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | Required API key for the configured chat models |
| `GENERATION_MODEL` | `openai/gpt-oss-120b` | Model used to draft answers and reformulate queries |
| `CRITIC_MODEL` | `openai/gpt-oss-20b` | Model used to check groundedness |
| `MAX_RETRIES` | `2` | Default retry budget; users can tune it in the sidebar |
| `CHROMA_DIR` | `./chroma_store` | Local vector-store directory |

If your provider exposes different compatible model IDs, set `GENERATION_MODEL` and `CRITIC_MODEL` without changing the code.

## Project structure

```text
self-healing-rag/
├── streamlit_app/
│   ├── app.py          # Workspace UI, ingestion, answer/evidence presentation
│   ├── graph.py        # LangGraph workflow and per-query configuration
│   ├── nodes.py        # Retrieval, generation, critique, recovery, fallback
│   ├── retrieval.py    # PDF extraction, chunking, Chroma index helpers
│   ├── presentation.py # Answer label logic (grounded / no evidence / fallback)
│   └── requirements.txt
├── tests/              # Unit tests for nodes, retrieval and answer labels
├── assets/             # Demo media and screenshots
├── .github/workflows/  # CI: lint, compile check and tests (Python 3.11 and 3.12)
├── LICENSE
└── README.md
```

## Design principles

**Evidence before confidence.** The answer is presented alongside the retrieved excerpts that informed it. **Graceful uncertainty.** A failed critic response is treated as unsafe, not silently accepted. **Configurable boundaries.** Retry budget and model IDs are explicit controls. **Small surface area.** The app remains easy to run, inspect, and deploy.

## Deployment

The repository is compatible with Streamlit Community Cloud and other container-based Streamlit hosts. Set `GROQ_API_KEY` and, if needed, the model environment variables in the host's secrets/configuration panel. Each Streamlit session receives its own Chroma collection, so uploaded documents are not intentionally shared between users. The current vector store is still process-local; persistent multi-user storage would be the next infrastructure step.

## Limitations and next steps

PDFs with no extractable text need OCR before indexing. The critic is a practical guardrail, not a formal guarantee, so an evaluation set would be the next step for measuring retry success and groundedness precision.

## License

Distributed under the MIT License. See [LICENSE](LICENSE).

<div align="center"><sub>Built by Ayush Singh Tomar · Designed for trustworthy RAG demos</sub></div>
