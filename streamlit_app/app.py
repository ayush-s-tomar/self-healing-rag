import html
import os
import tempfile
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from graph import run_query
from retrieval import (
    collection_is_empty,
    collection_stats,
    configure_collection,
    ingest_pdf,
    reset_collection,
    session_collection_name,
)

st.set_page_config(
    page_title="Self-Healing RAG · Grounded answers",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# The app deliberately owns its visual language instead of relying on Streamlit's
# default red accent. Keep selectors broad so the experience survives minor
# Streamlit DOM changes.
st.markdown(
    """
<style>
:root { --ink:#eaf0ff; --muted:#8b98b5; --line:rgba(157,174,216,.16); --violet:#8b7cff; --cyan:#62d9ff; --bg:#070b14; }
[data-testid="stAppViewContainer"] { background: radial-gradient(circle at 80% -10%, rgba(93,77,190,.23), transparent 34rem), var(--bg); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: rgba(10,15,28,.88); border-right:1px solid var(--line); }
.block-container { max-width: 1220px; padding: 3.2rem 3rem 4rem; }
.shr-kicker { color:var(--cyan); font-size:.72rem; font-weight:800; letter-spacing:.16em; text-transform:uppercase; margin-bottom:.65rem; }
.shr-hero { display:flex; justify-content:space-between; gap:2rem; align-items:flex-end; margin-bottom:2.2rem; }
.shr-hero h1 { font-size:clamp(2.2rem,5vw,4.6rem); letter-spacing:-.065em; line-height:.98; margin:0; max-width:780px; }
.shr-hero h1 span { background:linear-gradient(100deg,#fff 15%,#aaa0ff 58%,#62d9ff); -webkit-background-clip:text; background-clip:text; color:transparent; }
.shr-hero p { color:var(--muted); font-size:1.04rem; line-height:1.65; max-width:650px; margin:.9rem 0 0; }
.shr-pill { border:1px solid rgba(98,217,255,.27); background:rgba(98,217,255,.07); border-radius:999px; color:#bfefff; padding:.5rem .75rem; white-space:nowrap; font-size:.78rem; }
.shr-card { border:1px solid var(--line); border-radius:20px; background:linear-gradient(145deg,rgba(24,32,54,.78),rgba(10,15,28,.72)); padding:1.2rem 1.35rem; box-shadow:0 20px 60px rgba(0,0,0,.16); }
.shr-card h3 { margin:0 0 .45rem; font-size:1rem; }
.shr-muted { color:var(--muted); font-size:.88rem; line-height:1.55; }
.shr-metric { font-size:1.55rem; font-weight:800; letter-spacing:-.04em; }
.shr-label { color:var(--muted); font-size:.72rem; text-transform:uppercase; letter-spacing:.1em; }
.shr-answer { border:1px solid rgba(139,124,255,.35); border-radius:20px; padding:1.5rem 1.6rem; background:linear-gradient(135deg,rgba(83,68,174,.18),rgba(22,31,54,.7)); line-height:1.75; font-size:1.04rem; }
.shr-source { border-left:2px solid var(--cyan); padding:.65rem .85rem; margin:.55rem 0; background:rgba(98,217,255,.04); border-radius:0 10px 10px 0; }
.shr-source small { color:var(--muted); }
.shr-step { border:1px solid var(--line); border-radius:12px; padding:.7rem .85rem; margin:.45rem 0; background:rgba(255,255,255,.025); }
.shr-footer { color:#66728b; border-top:1px solid var(--line); margin-top:3rem; padding-top:1rem; font-size:.78rem; }
button[kind="primary"], [data-testid="stFormSubmitButton"] button { background:linear-gradient(135deg,var(--violet),#6253df)!important; border:0!important; box-shadow:0 8px 24px rgba(105,87,225,.28); }
[data-testid="stFileUploader"] section { border:1px dashed rgba(139,124,255,.4); background:rgba(139,124,255,.04); }
</style>
""",
    unsafe_allow_html=True,
)

if "answer_state" not in st.session_state:
    st.session_state.answer_state = None
if "query" not in st.session_state:
    st.session_state.query = ""
if "shr_session_id" not in st.session_state:
    st.session_state.shr_session_id = uuid.uuid4().hex

configure_collection(session_collection_name(st.session_state.shr_session_id))

with st.sidebar:
    st.markdown("### ◈ Knowledge workspace")
    st.caption("Build a private, grounded context window for your questions.")
    uploaded_files = st.file_uploader(
        "Add one or more PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Documents stay in this app session and are searchable together.",
    )
    if uploaded_files and st.button(
        "Index documents", type="primary", use_container_width=True
    ):
        progress = st.progress(0, text="Preparing document index…")
        total_chunks = 0
        indexed = []
        for index, uploaded in enumerate(uploaded_files):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name
            try:
                try:
                    chunks = ingest_pdf(tmp_path, source_name=uploaded.name)
                except Exception as exc:  # noqa: BLE001 - surface any provider/PDF failure in the UI
                    st.error(f"Could not index {uploaded.name}: {exc}")
                    chunks = 0
                if chunks:
                    indexed.append(uploaded.name)
                    total_chunks += chunks
            finally:
                Path(tmp_path).unlink(missing_ok=True)
            progress.progress(
                (index + 1) / len(uploaded_files), text=f"Indexed {uploaded.name}"
            )
        progress.empty()
        if indexed:
            st.success(f"Indexed {len(indexed)} document(s) · {total_chunks} chunks")
            st.session_state.answer_state = None
        else:
            st.error(
                "No extractable text was found. Scanned PDFs need OCR before upload."
            )

    stats = collection_stats()
    st.divider()
    st.markdown("**Current context**")
    st.metric("Indexed chunks", stats["chunks"])
    if stats["sources"]:
        st.caption("Sources")
        for source in stats["sources"]:
            st.markdown(f"`{html.escape(source)}`")
    else:
        st.caption("No documents indexed yet")

    st.divider()
    max_retries = st.slider(
        "Self-healing retries", 0, 4, int(os.getenv("MAX_RETRIES", "2"))
    )
    if st.button("Clear workspace", use_container_width=True):
        reset_collection()
        st.session_state.answer_state = None
        st.session_state.query = ""
        st.rerun()
    st.caption(
        "Tip: ask a question using different wording from the document to watch the recovery loop work."
    )

st.markdown(
    '<div class="shr-hero"><div><div class="shr-kicker">Grounded intelligence · visible reasoning</div>'
    "<h1>Answers that <span>check themselves.</span></h1>"
    "<p>Upload your source material, ask anything, and watch the system retrieve, generate, critique, and recover before it answers.</p>"
    '</div><div class="shr-pill">● Self-healing pipeline online</div></div>',
    unsafe_allow_html=True,
)

stats = collection_stats()
metric_cols = st.columns(3)
for col, value, label in zip(
    metric_cols,
    [stats["sources"].__len__(), stats["chunks"], max_retries],
    ["Documents", "Searchable chunks", "Retry budget"],
):
    with col:
        st.markdown(
            f'<div class="shr-card"><div class="shr-metric">{value}</div><div class="shr-label">{label}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")
if collection_is_empty():
    st.markdown(
        '<div class="shr-card"><h3>Your workspace is ready</h3><div class="shr-muted">Add a PDF from the left sidebar to create your searchable context. Then ask a question here. The first query may take a little longer while local embeddings warm up.</div></div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown("#### Ask your workspace")
    examples = [
        "Give me the executive summary",
        "What are the key risks?",
        "Which figures or dates matter most?",
    ]
    example_cols = st.columns(3)
    for col, example in zip(example_cols, examples):
        if col.button(example, use_container_width=True):
            st.session_state.query = example

with st.form("query_form", clear_on_submit=False):
    query = st.text_area(
        "Question",
        key="query",
        placeholder="Ask a question about your indexed documents…",
        height=92,
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button(
        "Run grounded answer  →", type="primary", use_container_width=True
    )

if submitted:
    if collection_is_empty():
        st.warning("Index at least one PDF before asking a question.")
    elif not query.strip():
        st.warning("Enter a question first.")
    else:
        with st.spinner("Retrieving context · generating · checking groundedness…"):
            try:
                st.session_state.answer_state = run_query(
                    query.strip(), max_retries=max_retries
                )
            except Exception as exc:  # noqa: BLE001 - surface any provider/network failure in the UI
                st.session_state.answer_state = None
                st.error(
                    "The answer service could not complete this request. Check your API key, model name, and network connection, then try again."
                )
                with st.expander("Technical details"):
                    st.code(str(exc))

result = st.session_state.answer_state
if result:
    grounded = result.get("grounded", False)
    status = result.get("final_status", "unknown")
    retry_count = result.get("retry_count", 0)
    confidence = result.get("groundedness_confidence", 0.0)
    answer = result.get("answer", "")
    badge = (
        "Grounded answer" if status == "answered" and grounded else "Cautious fallback"
    )
    color = "#72e6b2" if status == "answered" and grounded else "#ffd27d"
    st.markdown(
        f'<div style="color:{color};font-weight:800;letter-spacing:.08em;text-transform:uppercase;font-size:.75rem;margin:1.7rem 0 .65rem">● {badge} · {retry_count} recovery attempt(s)</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="shr-answer">{html.escape(answer).replace(chr(10), "<br>")}</div>',
        unsafe_allow_html=True,
    )

    quality_cols = st.columns(3)
    quality_values = [
        f"{confidence:.0%}",
        str(len(result.get("retrieved_chunks", []))),
        str(retry_count),
    ]
    quality_labels = ["Groundedness confidence", "Evidence chunks", "Recovery attempts"]
    for col, value, label in zip(quality_cols, quality_values, quality_labels):
        with col:
            st.markdown(
                f'<div class="shr-card"><div class="shr-metric">{value}</div><div class="shr-label">{label}</div></div>',
                unsafe_allow_html=True,
            )

    unsupported = result.get("unsupported_claims", [])
    if unsupported:
        st.warning(
            "The critic flagged these claims as insufficiently supported: "
            + "; ".join(unsupported)
        )

    sources = result.get("retrieved_chunks", [])
    source_text = "\n\n".join(
        f"[{c.get('source', 'unknown')} · page {c.get('page', '?')}]\n{c.get('text', '')}"
        for c in sources
    )
    download_text = f"Question: {query}\n\nAnswer:\n{answer}\n\nSources:\n{source_text}"
    download_col, _ = st.columns([1, 3])
    with download_col:
        st.download_button(
            "Download answer",
            download_text,
            file_name="grounded-answer.txt",
            mime="text/plain",
            use_container_width=True,
        )

    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        st.markdown("#### Evidence used")
        seen = set()
        for chunk in sources:
            source = chunk.get("source", "unknown")
            page = chunk.get("page", "?")
            key = (source, page, chunk.get("text", "")[:80])
            if key in seen:
                continue
            seen.add(key)
            excerpt = html.escape(chunk.get("text", "").replace("\n", " "))
            st.markdown(
                f'<div class="shr-source"><strong>{html.escape(source)} · page {page}</strong><br><small>Relevance {chunk.get("relevance", 0):.0%} · {excerpt[:420]}…</small></div>',
                unsafe_allow_html=True,
            )
    with right:
        st.markdown("#### Self-healing trace")
        for index, step in enumerate(result.get("trace", []), 1):
            name = step.get("step", "event").replace("_", " ").title()
            detail = (
                step.get("reason")
                or step.get("query_used")
                or step.get("new_query")
                or "Completed"
            )
            st.markdown(
                f'<div class="shr-step"><strong>{index:02d} · {html.escape(name)}</strong><br><span class="shr-muted">{html.escape(str(detail))[:220]}</span></div>',
                unsafe_allow_html=True,
            )

st.markdown(
    '<div class="shr-footer">Self-Healing RAG · LangGraph orchestration · Chroma retrieval · Provider-configurable models · <a href="https://github.com/ayush-s-tomar/self-healing-rag">Source on GitHub</a></div>',
    unsafe_allow_html=True,
)
