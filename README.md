<!-- TODO 1 (check first): BOTH models this README names were shut down by Groq on 2026-08-16:
llama-3.1-8b-instant (critic) and llama-3.3-70b-versatile (generator). If graph.py/nodes.py still call
them, generation and critique both fail. Migrate to openai/gpt-oss-20b (critic) and openai/gpt-oss-120b
(generator), read both IDs from env vars, and raise max_tokens: gpt-oss spends part of it on reasoning.
Also check what the critic does with empty or unparseable output. If that counts as 'not grounded', every
question burns the retry budget and returns the fallback answer, which looks like an honest refusal instead
of an error. After migrating, re-read the Design trade-off paragraph: reasoning models change the
'critic is cheap and fast' argument.
TODO 2: hosting contradiction. The live demo URL is rag-critic-loop.streamlit.app (Streamlit Cloud), but
Tech Stack, Deployment and the cold-start notes say Hugging Face Spaces (Docker). Confirm which is true
and fix Tech Stack, Deployment, Getting Started note and the cold-start limitation to match. -->

<div align="center">

# 🔁 Self-Healing RAG

**A Retrieval-Augmented Generation pipeline that critiques its own answers — and retries instead of hallucinating.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://rag-critic-loop.streamlit.app/)
[![LangGraph](https://img.shields.io/badge/LangGraph-cyclical%20StateGraph-1C3C3C)](https://www.langchain.com/langgraph)
[![Groq](https://img.shields.io/badge/Groq-LLaMA%203.1%20%2F%203.3-F55036?logo=groq&logoColor=white)](https://groq.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/ayush-s-tomar/self-healing-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/ayush-s-tomar/self-healing-rag/actions/workflows/ci.yml)
[![Open Issues](https://img.shields.io/github/issues/ayush-s-tomar/self-healing-rag)](https://github.com/ayush-s-tomar/self-healing-rag/issues)
[![Last Commit](https://img.shields.io/github/last-commit/ayush-s-tomar/self-healing-rag)](https://github.com/ayush-s-tomar/self-healing-rag/commits/main)

[**🚀 Live Demo**](https://rag-critic-loop.streamlit.app/) · [Report Bug](https://github.com/ayush-s-tomar/self-healing-rag/issues) · [Request Feature](https://github.com/ayush-s-tomar/self-healing-rag/issues)

</div>

---

## 📖 Overview

Most RAG pipelines retrieve documents, stuff them into a prompt, and generate an answer — full stop. If the retrieved context is thin or the generator drifts, the result is a confident hallucination with no safety net.

**Self-Healing RAG** adds a closed loop: a **critic** model checks whether the generated answer is actually grounded in the retrieved documents. If it isn't, the pipeline **reformulates the query and retries** — up to a configurable retry limit — before falling back gracefully. You can watch this entire decision process happen live in the **"Self-healing trace"** panel of the app.

**TL;DR**
- 🔁 **Retries instead of hallucinating** — a critic model checks groundedness after every generation; if the answer isn't supported by the retrieved context, the pipeline reformulates the query and tries again, up to a configurable limit, before an honest fallback.
- 🧠 **Two-model split by design** — a fast model handles groundedness critique while a larger model handles generation, so the safety check doesn't add generation-level latency.
- 🔍 **The reasoning is visible, not a black box** — the self-healing trace panel shows every retrieval, critique, and retry step live, not just the final answer.
- 🏗️ **Built as a real cyclical graph**, not a linear chain — implemented as a LangGraph `StateGraph` with an explicit `retrieve → generate → critique → route` loop.

---

## 📚 Contents

[Demo](#-demo) · [Features](#-features) · [Architecture](#️-architecture) · [Getting Started](#-getting-started) · [Project Structure](#-project-structure) · [Tech Stack](#️-tech-stack) · [Deployment](#️-deployment) · [Known Limitations](#️-known-limitations) · [Roadmap](#️-roadmap) · [Contributing](#-contributing) · [License](#-license)

---

## 🎥 Demo

<p align="center">
  <img src="assets/self_healing_rag_demo.gif" alt="Self-Healing RAG demo — query triggering a retrieve, critique, and retry loop" width="800" />
</p>

<details>
<summary><b>📷 Screenshots + 🎥 full walkthrough video</b></summary>
<br/>

<p align="center">
  <img src="assets/screenshot1.png" width="45%" alt="Self-Healing RAG main interface with PDF upload and query box" />
  <img src="assets/screenshot2.png" width="45%" alt="Self-healing trace panel showing a retry after a failed groundedness check" />
</p>

<br/>

https://github.com/user-attachments/assets/64c62ba5-f80b-48aa-86fc-e30ab216332d

</details>

---

## ✨ Features

- 🔄 **Cyclical self-correction loop** — built as a `StateGraph` in [LangGraph](https://www.langchain.com/langgraph), not a linear chain
- 🧠 **Two-model split** — a fast LLaMA 3.1 8B critic judges groundedness while LLaMA 3.3 70B (via [Groq](https://groq.com/)) handles generation
- 📚 **PDF ingestion** — upload any PDF and query it directly from the sidebar
- 🔍 **Transparent reasoning** — expand the self-healing trace to see every retrieval, critique, and retry step in real time
- 🛡️ **Graceful fallback** — after the retry budget is exhausted, the app returns an honest fallback answer instead of guessing
- 🗄️ **Vector storage** via [Chroma](https://www.trychroma.com/)

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Retrieve from Chroma]
    B --> C["Generate Answer (LLaMA 3.3 70B)"]
    C --> D{"Critic: Is it grounded? (LLaMA 3.1 8B)"}
    D -- Grounded --> E[✅ Accept Answer]
    D -- "Not grounded, retries left" --> F["Reformulate Query"]
    F --> B
    D -- Retries exhausted --> G[⚠️ Fallback Answer]
```

The loop is implemented as a cyclical LangGraph `StateGraph`: `retrieve → generate → critique → route`, where `route_after_critique` decides whether to `accept`, `retry`, or `fallback` based on the critic's groundedness verdict and the current retry count.

**Design trade-off:** the critic runs on a smaller, faster model (LLaMA 3.1 8B) than the generator (LLaMA 3.3 70B) on purpose — groundedness checking is a simpler judgment call than generation, so the safety loop adds a retry path without doubling end-to-end latency on the common, already-grounded case.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- A [Groq API key](https://console.groq.com/keys)

### Installation

```bash
# Clone the repo
git clone https://github.com/ayush-s-tomar/self-healing-rag.git
cd self-healing-rag/streamlit_app

# Install dependencies
pip install -r requirements.txt

# Set your Groq API key
export GROQ_API_KEY="your-key-here"   # on Windows: setx GROQ_API_KEY "your-key-here"

# Run the app
streamlit run app.py
```

The app will be available at `http://localhost:8501`.

> **Note (hosted demo only, not local runs):** on free/constrained CPU hosting, PDF ingestion and the first query may take 20–30 seconds while models warm up. This doesn't apply when running locally on your own machine.

---

## 🧰 Project Structure

```
self-healing-rag/
├── streamlit_app/
│   ├── app.py            # Streamlit UI entry point
│   ├── graph.py           # LangGraph StateGraph definition
│   ├── nodes.py            # Node functions: generate, critique, fallback, routing
│   ├── retrieval.py        # Chroma-backed retrieval logic
│   └── requirements.txt
├── assets/                 # Screenshots and media used in this README
├── .github/workflows/ci.yml
├── LICENSE
└── README.md
```

---

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| Orchestration | [LangGraph](https://www.langchain.com/langgraph) |
| LLM inference | [Groq](https://groq.com/) (`llama-3.1-8b-instant` critic / `llama-3.3-70b-versatile` generator — **both shut down by Groq 2026-08-16, migration unconfirmed, see TODO at top**) |
| Vector store | [Chroma](https://www.trychroma.com/) |
| UI | [Streamlit](https://streamlit.io/) |
| Deployment | Hugging Face Spaces (Docker) |

---

## ☁️ Deployment

The live demo runs on **Hugging Face Spaces**, using the Docker SDK:

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space) → SDK: **Docker**
2. Push this repo to the Space's git remote (Spaces build directly from a `Dockerfile` at the repo root, or from `streamlit_app/` if you point the Space config at that subdirectory)
3. Add `GROQ_API_KEY` under **Settings → Repository secrets**
4. The Space builds and serves the Streamlit app automatically on push

Because the app has no external database — Chroma runs in-process and PDFs are ingested per-session — there's no separate data layer to provision.

---

## ⚠️ Known Limitations

- **The whole loop may currently be broken.** Both Groq models this app calls (`llama-3.1-8b-instant` as critic, `llama-3.3-70b-versatile` as generator) were shut down on 2026-08-16, and the migration is unconfirmed as of this writing — see the TODO at the top of this file before relying on the live demo.
- **The loop's own effectiveness isn't quantified yet** — the retry mechanism is real and functional, but there's no eval measuring how often the critic actually catches an ungrounded answer, or how often a retry fixes it. This is the top Roadmap item below, not a hidden gap.
- **No cross-session persistence** — Chroma runs in-process and PDFs are ingested per session, so re-opening the app means re-uploading your document; nothing is saved between visits.
- **Retry limit is hardcoded, not user-configurable** — it's set in code rather than exposed in the UI, so you can't currently tune how aggressively the loop retries without editing `graph.py`.
- **Free-tier cold start** — on Hugging Face Spaces' free CPU tier, PDF ingestion and the first query can take 20–30 seconds while models warm up (see [Getting Started](#-getting-started)).

---

## 🗺️ Roadmap

- [ ] Migrate the generator and critic to `openai/gpt-oss-120b` and `openai/gpt-oss-20b`, and read both model IDs from environment variables so the next Groq retirement is a config change
- [x] Cyclical retrieve → generate → critique → retry loop (LangGraph `StateGraph`)
- [x] Two-model split (fast critic, larger generator)
- [x] Live self-healing trace panel
- [x] PDF ingestion via sidebar upload
- [x] Graceful fallback after retry budget exhausted
- [ ] Quantify the loop's own value — measure groundedness-failure rate and retry success rate on a small labeled query set, the way [ResumeIQ](https://github.com/ayush-s-tomar/ResumeIQ) evaluates its ATS scorer
- [ ] Multi-document / multi-PDF sessions
- [ ] Configurable retry limit exposed in the UI (currently set in code)
- [ ] Persistent vector store option for repeat queries across sessions

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](https://github.com/ayush-s-tomar/self-healing-rag/issues).

1. Fork the project
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for more information.

## 🙋 Author

**Ayush Singh Tomar**
[GitHub](https://github.com/ayush-s-tomar) · [LinkedIn](https://www.linkedin.com/in/ayushsinghtomar) · [Portfolio](https://ayush-s-tomar.vercel.app)

---

<div align="center">
<sub>If this project helped you, consider giving it a ⭐!</sub>
</div>
