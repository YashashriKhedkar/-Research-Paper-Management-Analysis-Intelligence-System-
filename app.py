import streamlit as st
import os
import tempfile
from backend import ResearchAssistant

# Page Config
st.set_page_config(page_title="GA02: Research AI Assistant", layout="wide")

# Initialize Session State
if "assistant" not in st.session_state:
    st.session_state.assistant = ResearchAssistant()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- SIDEBAR ---
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Enter OpenAI API Key", type="password")
    
    if api_key:
        st.session_state.assistant.set_api_key(api_key)
        st.success("API Key Accepted")

    st.divider()
    
    st.header("Paper Ingestion")
    uploaded_file = st.file_uploader("Upload a Research PDF", type="pdf")
    
    if uploaded_file and api_key:
        if st.button("Process Paper"):
            with st.spinner("Reading and Indexing..."):
                # Save temp file
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name

                # Process
                chunks = st.session_state.assistant.process_pdf(tmp_path)
                st.session_state.assistant.create_vector_store(chunks)
                st.session_state.assistant.setup_qa_chain()
                
                st.success(f"Indexed {len(chunks)} chunks!")
                os.remove(tmp_path) # Clean up

# --- MAIN CHAT INTERFACE ---
st.title("Research Paper Intelligence System")

# Display Chat History
for role, message in st.session_state.chat_history:
    with st.chat_message(role):
        st.write(message)

# User Input
user_query = st.chat_input("Ask a question about the paper...")

if user_query:
    if not api_key:
        st.error("Please enter an API Key first.")
    else:
        # User Message
        st.session_state.chat_history.append(("user", user_query))
        with st.chat_message("user"):
            st.write(user_query)

        # AI Response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources = st.session_state.assistant.ask_question(user_query)
                st.write(answer)
                st.caption(f"Sources: Pages {list(set(sources))}")
        
        st.session_state.chat_history.append(("assistant", answer))