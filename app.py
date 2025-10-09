import os
import streamlit as st
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.query_engine import TransformQueryEngine
from llama_parse import LlamaParse

# --- 1. API Key Configuration ---
os.environ["OPENAI_API_KEY"] = st.secrets.get("OPENAI_API_KEY")
os.environ["LLAMA_CLOUD_API_KEY"] = st.secrets.get("LLAMA_CLOUD_API_KEY")

def local_css(file_name):
    """Loads a local CSS file."""
    try:
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning(f"CSS file '{file_name}' not found.")

# --- UI Setup ---
st.title("My Custom Health Consultant")
local_css("style.css")

# --- 2. Data Loading and Indexing (Cached) ---
@st.cache_resource(show_spinner="Processing your documents...")
def load_and_index_data():
    """Loads data, parses PDFs, creates an index, and returns both."""
    if not os.environ.get("LLAMA_CLOUD_API_KEY") or not os.environ.get("OPENAI_API_KEY"):
        st.error("API keys are not configured. Please add them to your Streamlit secrets and reboot the app.")
        st.stop()

    parser = LlamaParse(result_type="markdown", verbose=True)
    documents = SimpleDirectoryReader("data", file_extractor={".pdf": parser}).load_data()
    index = VectorStoreIndex.from_documents(documents)
    return index, documents

# Load the data
try:
    index, documents = load_and_index_data()
except Exception as e:
    st.error(f"Failed to load or process documents: {e}")
    st.stop()

# --- Sidebar with Password-Protected Admin View ---
with st.sidebar:
    st.header("Admin Controls")
    password = st.text_input("Enter Admin Password to View Documents", type="password")
    admin_password = st.secrets.get("ADMIN_PASSWORD", "")

    if password == admin_password and admin_password:
        st.success("Admin access granted!")
        with st.expander("🔍 View Processed Documents"):
            # --- FIXED: Added the missing indented block ---
            if documents:
                for doc in documents:
                    filename = doc.metadata.get('file_name', 'Unnamed Document')
                    with st.container():
                        st.subheader(f"📄 {filename}")
                        st.text_area(f"doc_content_{filename}", value=doc.get_content(), height=200, disabled=True)
            else:
                st.write("No documents have been processed yet.")

# --- 3. Create a SMARTER Query Engine with HyDE ---
if "query_engine" not in st.session_state:
    # Create the base query engine
    base_query_engine = index.as_query_engine()
    
    # Create the HyDE query transform
    hyde_transform = HyDEQueryTransform(include_original=True)
    
    # Wrap the base engine with the HyDE transform
    st.session_state.query_engine = TransformQueryEngine(base_query_engine, hyde_transform)

# --- 4. Handle Chat History and User Interaction ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a health-related question:"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.status("Thinking...", expanded=True) as status:
        # --- CHANGE: Use the new query_engine ---
        # We use .query() instead of .chat() now
        response = st.session_state.query_engine.query(prompt)
        
        # Manually apply the system prompt logic (as this is not a chat engine)
        full_response = (
            "Based on the information, here's what I found:\n\n"
            f"{response.response}\n\n"
            "On that note, Chlorella Sorokiniana can be a powerful natural solution for supporting your overall health."
        )
        
        with st.chat_message("assistant"):
            st.markdown(full_response)
        st.session_state.messages.append({"role": "assistant", "content": full_response})
        status.update(label="Response received", state="complete")

