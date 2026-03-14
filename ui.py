import streamlit as st
import requests
import tempfile
import os

BACKEND = "http://localhost:8000"

st.set_page_config(page_title="RAG Assistant", layout="wide")

st.title(" RAG Document Assistant")

# ---------- Upload & Ingest ----------
st.header("Upload Document")

uploaded = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded.read())
        pdf_path = tmp.name

    st.success(f"PDF saved to: `{pdf_path}`")

    if st.button("Ingest Document"):
        # Use /ingest/sync — works without Inngest CLI installed
        with st.spinner("Ingesting PDF... (chunking + embedding, may take ~20s)"):
            r = requests.post(
                f"{BACKEND}/ingest/sync",
                json={"pdf_path": pdf_path, "source_id": uploaded.name},
                timeout=120
            )
        if r.ok:
            data = r.json()
            st.success(f"Ingested {data['ingested']} chunks from '{data['source_id']}'")
        else:
            st.error(f"Ingestion failed: {r.text}")

# ---------- Query ----------
st.header("Ask Questions")

question = st.text_input("Enter your question")

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question first.")
    else:
        with st.spinner("Thinking..."):
            r = requests.post(
                f"{BACKEND}/query",
                json={"question": question, "top_k": 5}
            )

            if r.ok:
                data = r.json()
                st.markdown("###  Answer")
                st.write(data["answer"])

                st.markdown("### 📄 Sources")
                if data["sources"]:
                    for s in data["sources"]:
                        st.write(s)
                else:
                    st.info("No sources returned.")
            else:
                st.error(f"Query failed: {r.text}")
