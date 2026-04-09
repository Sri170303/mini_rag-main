import streamlit as st
from utils import fetch_google_drive_md
from rag import process_documents, get_rag_chain, format_docs
import os
from config import CHROMA_DB_DIR, DATA_DIR

st.set_page_config(page_title="Mini RAG Application", page_icon="📚", layout="wide")

st.title("📚 Mini RAG Application")

# Sidebar for document management
with st.sidebar:
    st.header("📁 Document Management")
    
    # Display list of saved documents
    st.subheader("Saved Documents")
    if os.path.exists(DATA_DIR):
        files = [f for f in os.listdir(DATA_DIR) if f.endswith('.md')]
        if files:
            st.write("Current documents in data folder:")
            for file in files:
                st.write(f"• {file}")
        else:
            st.info("No .md documents found.")
    else:
        st.warning("Data folder does not exist yet.")
    
    st.divider()
    
    # URL input
    url = st.text_input("Paste Google Drive URL for .md file", placeholder="https://drive.google.com/...")
    
    if st.button("📥 Fetch and Save Document", type="primary"):
        if url:
            try:
                filepath = fetch_google_drive_md(url)
                st.success(f"✅ Document saved to {filepath}")
                st.rerun()  # Refresh to show updated list
            except Exception as e:
                st.error(f"❌ Error: {e}")
        else:
            st.error("Please enter a URL")
    
    st.divider()
    
    # Process documents and create vector store
    if st.button("🔄 Process Documents and Create Vector Store", type="secondary"):
        try:
            vectorstore = process_documents()
            st.success("✅ Vector store created and persisted")
        except Exception as e:
            st.error(f"❌ Error processing documents: {e}")

# ==========================================
# MAIN AREA (UPDATED FOR STREAMING)
# ==========================================
if 'qa_history' not in st.session_state:
    st.session_state.qa_history = []
    # Add default first message
    st.session_state.qa_history.append({
        'role': 'assistant',
        'content': 'How can I help you today?',
        'docs': []
    })

st.header("Indecimal AI assistant")

# Show chat history using Streamlit's native chat UI
for msg in st.session_state.qa_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("docs"):
            with st.expander("View Reference Documents"):
                for i, doc in enumerate(msg["docs"], 1):
                    st.markdown(f"**Chunk {i}** - {doc.metadata.get('source', 'Unknown')}")
                    st.write(doc.page_content)

# Use chat_input instead of a form
if query := st.chat_input("Ask your question"):
    if not os.path.exists(CHROMA_DB_DIR):
        st.error("Vector store not found. Please process documents first.")
    else:
        # 1. Display user query immediately
        st.session_state.qa_history.append({"role": "user", "content": query, "docs": []})
        with st.chat_message("user"):
            st.markdown(query)

        # 2. Generate and stream the assistant's response
        with st.chat_message("assistant"):
            try:
                qa_chain, retriever = get_rag_chain()
                
                # Fetch documents first
                with st.spinner("Searching documents..."):
                    retrieved_docs = retriever.invoke(query)
                    context_text = format_docs(retrieved_docs)

                # Stream the response chunk by chunk
                message_placeholder = st.empty()
                full_response = ""
                
                # We use .stream() instead of .invoke()
                for chunk in qa_chain.stream({"context": context_text, "question": query}):
                    full_response += chunk
                    # Add a blinking cursor to show it is actively typing
                    message_placeholder.markdown(full_response + "▌")
                
                # Render final response without the cursor
                message_placeholder.markdown(full_response)
                
                # Display the reference documents
                if retrieved_docs:
                    with st.expander("View Reference Documents"):
                        for i, doc in enumerate(retrieved_docs, 1):
                            st.markdown(f"**Chunk {i}** - {doc.metadata.get('source', 'Unknown')}")
                            st.write(doc.page_content)

                # Save assistant response to history
                st.session_state.qa_history.append({
                    'role': 'assistant',
                    'content': full_response,
                    'docs': retrieved_docs,
                })

            except Exception as e:
                st.error(f"❌ Error generating answer: {e}")