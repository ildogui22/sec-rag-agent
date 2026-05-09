import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from ingestion.embedder import sync
from main import run

st.set_page_config(page_title="SEC Research Assistant", layout="centered")
st.title("SEC Filing Research Assistant")
st.caption("Ask cross-company questions across NVIDIA, AMD, and Intel 10-K filings.")

if "sync_done" not in st.session_state:
    st.session_state.sync_done = False

if not st.session_state.sync_done:
    with st.status("Checking vector store — this may take a few minutes on first run...", expanded=True) as status:
        def on_progress(msg):
            st.write(msg)
        sync(on_progress=on_progress)
        status.update(label="Vector store ready.", state="complete")
    st.session_state.sync_done = True

st.divider()

question = st.text_input(
    "Ask a question",
    placeholder="e.g. What are NVIDIA's main supply chain risks? Do AMD or Intel face the same?"
)

if st.button("Ask", disabled=not question):
    with st.spinner("Retrieving and analyzing filings..."):
        result = run(question)

    st.subheader("Answer")
    st.write(result["answer"])

    if result["verdict"]:
        st.subheader("Grounding verdicts")
        for ticker, verdict in result["verdict"].items():
            if verdict.startswith("GROUNDED"):
                st.success(f"**{ticker}** — {verdict}")
            else:
                st.error(f"**{ticker}** — {verdict}")
