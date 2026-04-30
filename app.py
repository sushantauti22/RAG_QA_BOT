"""
app.py — Streamlit Web UI for the RAG Document Q&A Bot
Run:
    streamlit run app.py
"""

import os
import sys
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Q&A Bot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main { background: #0f0f13; }
.block-container { padding-top: 2rem; max-width: 900px; }

.hero-title {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(135deg, #6ee7f7 0%, #a78bfa 60%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.2rem;
}
.hero-sub {
    color: #6b7280;
    font-size: 1rem;
    margin-bottom: 2rem;
}

.answer-box {
    background: #1a1a2e;
    border: 1px solid #2d2d44;
    border-left: 4px solid #6ee7f7;
    border-radius: 10px;
    padding: 1.4rem 1.6rem;
    font-size: 0.97rem;
    color: #e2e8f0;
    line-height: 1.7;
    margin-bottom: 1.4rem;
}

.chunk-card {
    background: #16213e;
    border: 1px solid #1f2d4a;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.7rem;
    font-size: 0.88rem;
}
.chunk-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #a78bfa;
    margin-bottom: 0.4rem;
}
.chunk-text {
    color: #94a3b8;
    line-height: 1.5;
}
.relevance-bar {
    height: 4px;
    border-radius: 2px;
    background: linear-gradient(90deg, #6ee7f7, #a78bfa);
    margin-top: 0.6rem;
}

.tag {
    display: inline-block;
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 99px;
    padding: 2px 10px;
    font-size: 0.75rem;
    color: #94a3b8;
    margin-right: 6px;
}

.stat-box {
    background: #1a1a2e;
    border: 1px solid #2d2d44;
    border-radius: 8px;
    padding: 1rem;
    text-align: center;
}
.stat-num {
    font-size: 1.6rem;
    font-weight: 700;
    color: #6ee7f7;
}
.stat-label {
    font-size: 0.78rem;
    color: #6b7280;
    margin-top: 2px;
}
.stTextInput > div > div > input {
    background: #1a1a2e !important;
    border: 1px solid #2d2d44 !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
}
.stButton > button {
    background: linear-gradient(135deg, #6ee7f7, #a78bfa) !important;
    color: #0f0f13 !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.5rem 2rem !important;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

@st.cache_resource
def get_collection_info():
    try:
        import chromadb
        client = chromadb.PersistentClient(path="chroma_db")
        col = client.get_collection("documents")
        metas = col.get(include=["metadatas"])["metadatas"]
        sources = sorted({m["source"] for m in metas})
        return col.count(), sources
    except Exception:
        return 0, []


def run_query(query: str, k: int):
    from qa import answer
    return answer(query, k=k)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    top_k = st.slider("Retrieved Chunks (k)", min_value=1, max_value=10, value=5,
                      help="How many document chunks to retrieve per query.")

    st.markdown("---")
    st.markdown("### 📂 Indexed Documents")
    chunk_count, sources = get_collection_info()

    if sources:
        for s in sources:
            st.markdown(f"- `{s}`")
        st.caption(f"{chunk_count} total chunks indexed")
    else:
        st.warning("No documents indexed yet.\nRun `python ingest.py` first.")

    st.markdown("---")
    st.markdown("### 💡 Example Queries")
    examples = [
        "What is the main topic of the documents?",
        "Summarize the key findings.",
        "What recommendations are made?",
        "Who are the main authors or stakeholders?",
        "What are the limitations discussed?",
    ]
    for ex in examples:
        if st.button(ex, key=ex):
            st.session_state["prefill"] = ex

    st.markdown("---")
    st.caption("RAG Q&A Bot · Built with OpenAI + ChromaDB + Streamlit")


# ── Main UI ───────────────────────────────────────────────────────────────────

st.markdown('<div class="hero-title">📚 RAG Document Q&A</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Ask anything — grounded answers from your documents.</div>', unsafe_allow_html=True)

# Stats row
if chunk_count > 0:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="stat-box"><div class="stat-num">{len(sources)}</div><div class="stat-label">Documents</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="stat-box"><div class="stat-num">{chunk_count}</div><div class="stat-label">Chunks Indexed</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="stat-box"><div class="stat-num">{top_k}</div><div class="stat-label">Chunks Retrieved</div></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

# Query input
prefill = st.session_state.pop("prefill", "")
query = st.text_input("🔍 Your Question", value=prefill, placeholder="Type your question here…")

ask_col, _ = st.columns([1, 5])
with ask_col:
    ask = st.button("Ask →", use_container_width=True)

# Chat history
if "history" not in st.session_state:
    st.session_state.history = []

if ask and query.strip():
    if chunk_count == 0:
        st.error("❌ No documents indexed. Run `python ingest.py` first.")
    else:
        with st.spinner("Searching documents and generating answer…"):
            try:
                result = run_query(query.strip(), k=top_k)
                st.session_state.history.insert(0, result)
            except Exception as e:
                st.error(f"❌ Error: {e}")

# Display history
for result in st.session_state.history:
    st.markdown("---")
    st.markdown(f"**🙋 Question:** {result['query']}")

    st.markdown(f'<div class="answer-box">💬 {result["answer"]}</div>', unsafe_allow_html=True)

    with st.expander(f"📎 View {len(result['chunks'])} Retrieved Source Chunks"):
        for i, chunk in enumerate(result["chunks"], 1):
            score = round(1 - chunk["distance"], 3)
            bar_width = int(score * 100)
            st.markdown(f"""
<div class="chunk-card">
  <div class="chunk-meta">
    [{i}] {chunk['source']} &nbsp;·&nbsp; Page {chunk['page']} &nbsp;·&nbsp;
    <span style="color:#6ee7f7">Relevance: {score}</span>
  </div>
  <div class="chunk-text">{chunk['text'][:300]}{'…' if len(chunk['text']) > 300 else ''}</div>
  <div class="relevance-bar" style="width:{bar_width}%"></div>
</div>
""", unsafe_allow_html=True)

if not st.session_state.history:
    st.info("👆 Enter a question above to get started. Make sure you've run `python ingest.py` first.")
