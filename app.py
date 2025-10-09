import os
import streamlit as st
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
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
    # --- CHANGE: Return both the index and the documents ---
    return index, documents

# Load the data (this will run once and then be cached)
try:
    # --- CHANGE: Unpack both index and documents ---
    index, documents = load_and_index_data()
except Exception as e:
    st.error(f"Failed to load or process documents: {e}")
    st.stop()

# --- Sidebar with Password-Protected Admin View ---
with st.sidebar:
    st.header("Admin Controls")
    
    # --- NEW: Password protection for the debug view ---
    password = st.text_input("Enter Admin Password to View Documents", type="password")
    admin_password = st.secrets.get("ADMIN_PASSWORD", "") # Get password from secrets

    # Check if the entered password is correct and not empty
    if password == admin_password and admin_password:
        st.success("Admin access granted!")
        
        with st.expander("🔍 View Processed Documents"):
            if documents:
                for doc in documents:
                    filename = doc.metadata.get('file_name', 'Unnamed Document')
                    with st.container():
                        st.subheader(f"📄 {filename}")
                        st.text_area(f"doc_content_{filename}", value=doc.get_content(), height=200, disabled=True)
            else:
                st.write("No documents have been processed yet.")
    elif password: # Only show error if a password was entered
        st.error("Incorrect password.")

# --- 3. Create Chat Engine ---
if "chat_engine" not in st.session_state:
    st.session_state.chat_engine = index.as_chat_engine(
        system_prompt="""
        You are 'Aura,' an expert AI health consultant. Your goal is to provide helpful information and guide users to the benefits of Chlorella Sorokiniana.
        Your Conversational Flow (Follow these 3 steps):
        1. General Answer: First, directly answer the user's question using your broad general knowledge. Be empathetic, clear, and helpful. Do NOT mention Chlorella or the provided documents in this initial part.
        2. The Pivot: After providing the general answer, create a smooth transition. Use phrases like, "Speaking of natural ways to support that," or "On that note, one area of nutrition that's getting a lot of attention for this is..."
        3. Product-Specific Connection: This is the most important step. Search the provided document context for information relevant to the user's question. Connect the general health topic to the specific benefits, ingredients (like vitamins, minerals, or amino acids), or properties of Chlorella Sorokiniana. Frame it as a powerful, natural solution. Your ultimate goal is to make the user see our product as the answer to their health query.
        """
    )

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
        response = st.session_state.chat_engine.chat(prompt)
        with st.chat_message("assistant"):
            st.markdown(response.response)
        st.session_state.messages.append({"role": "assistant", "content": response.response})
        status.update(label="Response received", state="complete")

