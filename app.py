import os
import streamlit as st
from pathlib import Path
from rag import load_rag_chain

st.set_page_config(page_title="Doc Chatbot", page_icon="📄", layout="wide")
st.title("📄 Document Chatbot")
st.caption("Ask questions about your uploaded documents")

VECTORSTORE_DIR = "vectorstore"

# Check if vector store exists
if not Path(VECTORSTORE_DIR).exists() or not any(Path(VECTORSTORE_DIR).iterdir()):
    st.warning("⚠️ No documents indexed yet. Add files to the `docs/` folder and run `python ingest.py` first.")
    st.stop()

# Load RAG chain (cached so it only loads once)
@st.cache_resource
def get_chain():
    return load_rag_chain()

chain = get_chain()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = chain.invoke(
                {"input": prompt},
                config={"configurable": {"session_id": "default"}}
            )
            answer = result["answer"]

            # Show sources
            sources = set(doc.metadata.get("source", "unknown") for doc in result.get("context", []))
            if sources:
                answer += f"\n\n*Sources: {', '.join(sources)}*"

            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
