"""
streamlit_app.py
────────────────
Interactive Multi-Modal RAG QA interface.

Features:
  • PDF ingestion from sidebar upload
  • ColPali / Hybrid / BM25 retrieval mode toggle
  • Real-time answer generation with Gemini Flash
  • Visual evidence panel with retrieved page thumbnails
  • Citation display
  • Benchmark results viewer

Run:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

import streamlit as st
from PIL import Image

# ── Path setup ────────────────────────────────────────────────────
APP_DIR = Path(__file__).parent
ROOT    = APP_DIR.parent
sys.path.insert(0, str(ROOT))

import config
from retrieval.retriever import ColPaliRetriever, PageResult
from generation.vlm_answerer import VLMAnswerer

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="ColPali Multi-Modal RAG",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
  .main { background-color: #0e1117; }
  .stTextInput > div > div > input { border-radius: 8px; }
  .citation-box {
    background: #1e2130;
    border-left: 3px solid #4c8ef7;
    border-radius: 4px;
    padding: 10px 14px;
    margin: 6px 0;
    font-size: 0.85em;
    color: #a8b4c4;
  }
  .score-badge {
    display: inline-block;
    background: #2a3550;
    color: #7eb8f7;
    border-radius: 12px;
    padding: 2px 10px;
    font-size: 0.78em;
    font-weight: 600;
    margin-left: 6px;
  }
  .answer-block {
    background: #161b2a;
    border-radius: 8px;
    padding: 18px 20px;
    line-height: 1.7;
    font-size: 0.97em;
  }
  .modality-tag {
    display: inline-block;
    background: #1a2e45;
    color: #5ba4cf;
    border-radius: 10px;
    padding: 1px 8px;
    font-size: 0.75em;
    margin-left: 4px;
  }
  div[data-testid="stImage"] > img {
    border-radius: 6px;
    border: 1px solid #2a3550;
  }
  .stTabs [data-baseweb="tab"] {
    font-size: 0.9em;
  }
</style>
""", unsafe_allow_html=True)


# ── Session state initialisation ──────────────────────────────────
def init_state():
    defaults = {
        "retriever":      None,
        "answerer":       None,
        "index_name":     None,
        "history":        [],   # list of {question, results, answer, latency}
        "ingesting":      False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ── Helpers ───────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_retriever(index_name: str) -> ColPaliRetriever:
    return ColPaliRetriever(index_name=index_name)

@st.cache_resource(show_spinner=False)
def load_answerer() -> VLMAnswerer:
    return VLMAnswerer()


def available_indices() -> list[str]:
    return [
        f.stem.replace("_meta", "")
        for f in config.INDEX_DIR.glob("*_meta.json")
    ]


def ingest_pdfs_streamlit(uploaded_files, index_name: str, dpi: int) -> bool:
    """Ingest uploaded PDFs, showing progress in Streamlit."""
    from ingestion.ingest import ingest_pdfs

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        for uf in uploaded_files:
            dest = tmpdir / uf.name
            dest.write_bytes(uf.read())

        progress = st.progress(0, text="Starting ingestion…")
        try:
            ingest_pdfs(
                pdf_dir=tmpdir,
                index_name=index_name,
                dpi=dpi,
            )
            progress.progress(1.0, text="✓ Ingestion complete")
            return True
        except Exception as e:
            st.error(f"Ingestion failed: {e}")
            return False


# ── Sidebar ───────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("## 🔍 ColPali RAG")
        st.markdown("*Multi-Modal Document QA*")
        st.divider()

        # ── Index selection / creation ──
        st.markdown("### Index")
        indices = available_indices()

        if indices:
            selected = st.selectbox("Select index", indices, key="sel_index")
        else:
            selected = None
            st.info("No indices yet. Upload PDFs below to create one.")

        if selected and selected != st.session_state.index_name:
            with st.spinner("Loading index…"):
                st.session_state.retriever  = load_retriever(selected)
                st.session_state.answerer   = load_answerer()
                st.session_state.index_name = selected
            docs = st.session_state.retriever.list_documents()
            st.success(f"✓ {selected} loaded ({len(docs)} docs)")
            with st.expander("Documents in index"):
                for d in docs:
                    st.markdown(f"• {d}")

        st.divider()

        # ── Ingest new PDFs ──
        with st.expander("➕ Ingest new PDFs"):
            uploaded = st.file_uploader(
                "Upload PDF(s)", type="pdf", accept_multiple_files=True
            )
            new_index = st.text_input("Index name", value="my_index")
            dpi = st.slider("Render DPI", 72, 200, 150, step=25,
                            help="Higher = better quality, slower ingestion")

            if st.button("🚀 Ingest", disabled=not uploaded):
                with st.spinner("Ingesting… (may take several minutes)"):
                    ok = ingest_pdfs_streamlit(uploaded, new_index, dpi)
                if ok:
                    st.rerun()

        st.divider()

        # ── Retrieval settings ──
        st.markdown("### Settings")
        mode = st.radio(
            "Retrieval mode",
            ["colpali", "hybrid", "bm25"],
            horizontal=True,
            index=0,
            help="colpali=visual only | hybrid=visual+text | bm25=text only",
        )
        top_k = st.slider("Top-K pages", 1, 10, config.TOP_K)

        if mode == "hybrid":
            alpha = st.slider(
                "ColPali weight (α)",
                0.0, 1.0, config.HYBRID_ALPHA, 0.05,
                help="1.0 = pure ColPali; 0.0 = pure BM25",
            )
            if st.session_state.retriever:
                st.session_state.retriever.hybrid_alpha = alpha

        show_gen = st.toggle("Generate answers (VLM)", value=True)
        show_thumbs = st.toggle("Show page thumbnails", value=True)

        st.divider()
        st.markdown(
            "<small style='color:#555'>DSAI 413 – Assignment 1<br>"
            "ColPali + Gemini Flash + Qdrant</small>",
            unsafe_allow_html=True,
        )

    return mode, top_k, show_gen, show_thumbs


# ── Main panel ────────────────────────────────────────────────────

def render_result_card(result: PageResult, rank: int, show_thumb: bool):
    """Render a single retrieved page result card."""
    with st.container():
        col1, col2 = st.columns([1, 3] if show_thumb else [0, 1])

        if show_thumb:
            with col1:
                img = result.get_image()
                if img:
                    # Resize thumbnail
                    w, h = img.size
                    thumb_w = 180
                    img_thumb = img.resize((thumb_w, int(h * thumb_w / w)))
                    st.image(img_thumb, use_container_width=False)
                else:
                    st.markdown("*(image unavailable)*")

        with col2:
            score_disp = f"{result.hybrid_score:.4f}"
            st.markdown(
                f"**#{rank} — {result.citation}**"
                f'<span class="score-badge">score: {score_disp}</span>',
                unsafe_allow_html=True,
            )
            if result.text_snippet:
                snippet = result.text_snippet[:300].replace("\n", " ")
                st.markdown(
                    f'<div class="citation-box">📄 {snippet}…</div>',
                    unsafe_allow_html=True,
                )

        st.divider()


def render_answer(answer_text: str, citations: list[str], latency: float):
    """Render the VLM answer with formatted citations."""
    st.markdown("### 🤖 Answer")
    st.markdown(
        f'<div class="answer-block">{answer_text}</div>',
        unsafe_allow_html=True,
    )

    if citations:
        st.markdown("**Sources:**")
        for c in citations:
            st.markdown(f'<div class="citation-box">📎 {c}</div>', unsafe_allow_html=True)

    st.markdown(
        f"<small style='color:#444'>⏱ {latency:.2f}s total</small>",
        unsafe_allow_html=True,
    )


def render_main(mode: str, top_k: int, show_gen: bool, show_thumbs: bool):
    """Main content area."""
    st.title("Multi-Modal Document QA")
    st.markdown(
        "Ask questions over complex PDFs with tables, charts, and figures. "
        "Powered by **ColPali** (visual retrieval) + **Gemini Flash** (answer generation)."
    )

    tab_qa, tab_history, tab_eval, tab_about = st.tabs(
        ["💬 Q&A", "📋 History", "📊 Evaluation", "ℹ️ About"]
    )

    with tab_qa:
        if not st.session_state.retriever:
            st.warning("⬅️ Select or create an index in the sidebar to get started.")
            _render_demo_queries()
            return

        query = st.text_input(
            "Ask a question",
            placeholder="e.g. What are the key findings from the executive summary?",
            key="query_input",
        )

        col_submit, col_clear = st.columns([1, 5])
        with col_submit:
            submitted = st.button("Search 🔍", type="primary", use_container_width=True)
        with col_clear:
            if st.button("Clear history", use_container_width=False):
                st.session_state.history = []
                st.rerun()

        if submitted and query.strip():
            _run_query(query.strip(), mode, top_k, show_gen, show_thumbs)

    with tab_history:
        _render_history()

    with tab_eval:
        _render_eval_tab()

    with tab_about:
        _render_about()


def _run_query(query: str, mode: str, top_k: int, show_gen: bool, show_thumbs: bool):
    """Execute retrieval (+ generation) and display results."""
    retriever = st.session_state.retriever

    t0 = time.time()
    with st.spinner(f"Searching ({mode} mode)…"):
        results = retriever.search(query, top_k=top_k, mode=mode)
    retrieval_t = time.time() - t0

    if not results:
        st.warning("No results found. Try rephrasing your question.")
        return

    answer_text = ""
    gen_t = 0.0

    if show_gen and st.session_state.answerer:
        with st.spinner("Generating answer…"):
            t1 = time.time()
            try:
                ans = st.session_state.answerer.answer(query, results, max_pages=3)
                answer_text = ans.text
            except Exception as e:
                answer_text = f"⚠️ Generation error: {e}"
            gen_t = time.time() - t1

    total_t = retrieval_t + gen_t

    # Display answer
    if answer_text:
        render_answer(answer_text, [r.citation for r in results[:3]], total_t)
        st.markdown("---")

    # Display retrieved pages
    st.markdown(f"### 📄 Retrieved Evidence ({len(results)} pages)")
    st.markdown(
        f"<small style='color:#555'>Mode: **{mode}** • "
        f"Retrieval: {retrieval_t:.2f}s "
        f"{'• Generation: ' + f'{gen_t:.2f}s' if show_gen else ''}</small>",
        unsafe_allow_html=True,
    )
    st.markdown("")

    for rank, result in enumerate(results, 1):
        render_result_card(result, rank, show_thumbs)

    # Save to history
    st.session_state.history.append({
        "query":   query,
        "mode":    mode,
        "results": results,
        "answer":  answer_text,
        "latency": total_t,
    })


def _render_demo_queries():
    """Show sample queries when no index is loaded."""
    st.markdown("#### Example questions you can ask once an index is loaded:")
    examples = [
        ("📊 Table", "What is the total budget allocation in the report?"),
        ("📈 Chart",  "What trend does the main data chart show over the years?"),
        ("📝 Text",   "What are the key conclusions of the executive summary?"),
        ("🗺️ Figure", "What geographical regions are highlighted in the maps?"),
    ]
    for tag, q in examples:
        st.markdown(f"- **{tag}**: *{q}*")


def _render_history():
    """Render conversation history."""
    history = st.session_state.history
    if not history:
        st.info("No queries yet.")
        return

    for i, item in enumerate(reversed(history), 1):
        with st.expander(f"Q{len(history)-i+1}: {item['query'][:80]}…", expanded=(i == 1)):
            if item["answer"]:
                st.markdown(f"**Answer:** {item['answer'][:600]}")
            st.markdown(f"**Retrieved pages:** {', '.join(r.citation for r in item['results'])}")
            st.markdown(f"**Latency:** {item['latency']:.2f}s | **Mode:** {item['mode']}")


def _render_eval_tab():
    """Show evaluation results if available."""
    result_files = list(Path("eval/results").glob("*_summary.json")) if Path("eval/results").exists() else []

    if not result_files:
        st.info(
            "No evaluation results yet. Run:\n\n"
            "```bash\npython eval/benchmark.py --index_name YOUR_INDEX\n```"
        )
        return

    for rf in result_files:
        with open(rf) as f:
            summary = json.load(f)

        st.markdown(f"### {summary['index_name']} — Evaluation Summary")
        st.markdown(
            f"**Queries:** {summary['n_queries']} | "
            f"**Top-K:** {summary['top_k']} | "
            f"**Modes:** {', '.join(summary['modes_tested'])}"
        )

        import pandas as pd
        rows = []
        for mode, m in summary["per_mode"].items():
            rows.append({
                "Mode": mode,
                "Avg ColPali Score": f"{m.get('avg_retrieval_score', 0):.4f}",
                "Avg Latency (s)":   f"{m.get('avg_total_latency_s', 0):.2f}",
                "MRR":               f"{m.get('mrr', '-')}",
                "Recall@1":          f"{m.get('recall_at_1', '-')}",
                "Recall@5":          f"{m.get('recall_at_5', '-')}",
            })
        st.table(pd.DataFrame(rows))

        csv_path = rf.parent / rf.name.replace("_summary.json", "_benchmark.csv")
        if csv_path.exists():
            with open(csv_path) as f:
                st.download_button(
                    "Download full results CSV",
                    data=f.read(),
                    file_name=csv_path.name,
                    mime="text/csv",
                )


def _render_about():
    """System architecture overview."""
    st.markdown("""
## Architecture

```
User query (text)
        │
        ▼
  ColPali encoder ── (same model) ──► Page image embeddings (indexed)
        │                                       │
        │           MaxSim late interaction     │
        └──────────────────────────────────────►│
                                                │
                                         Qdrant ANN search
                                                │
                                         Top-K page images
                                                │
                                         Gemini 1.5 Flash
                                                │
                                    Answer + page citations
```

## Key Design Choices

| Component | Choice | Reason |
|---|---|---|
| Retrieval | ColPali / ColQwen2 | Visual-native — no OCR needed |
| Interaction | Late (MaxSim) | Best accuracy / speed trade-off |
| Vector store | Qdrant | Native multi-vector support |
| Hybrid | BM25 + ColPali fusion | Catches text-heavy queries |
| Generation | Gemini 1.5 Flash | Free tier, strong vision |

## ColPali: Why It's Different

Traditional RAG pipelines require:
> OCR → Layout detection → Table parsing → Text chunking → Embed text

ColPali does:
> Render page as image → Embed patches → MaxSim retrieval

This preserves **visual context** — charts, tables, figures — that text extraction destroys.

## Dataset
**ESA Annual Reports** and **WHO World Health Statistics** — publicly available,
visually rich, and domain-diverse.
    """)


# ── Entry point ───────────────────────────────────────────────────
def main():
    mode, top_k, show_gen, show_thumbs = render_sidebar()
    render_main(mode, top_k, show_gen, show_thumbs)

if __name__ == "__main__":
    main()
