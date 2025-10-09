import os
import streamlit as st
import pickle
from llama_index.core import StorageContext, load_index_from_storage

# --- Best Practice: Use Streamlit Secrets for API Keys ---
# Before running, create a file .streamlit/secrets.toml and add your keys:
# OPENAI_API_KEY = "sk-..."
# LLAMA_CLOUD_API_KEY = "llx-..."
os.environ["OPENAI_API_KEY"] = st.secrets.get("OPENAI_API_KEY")
os.environ["LLAMA_CLOUD_API_KEY"] = st.secrets.get("LLAMA_CLOUD_API_KEY")

def local_css(file_name):
    """Loads a local CSS file."""
    try:
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning(f"CSS file not found: {file_name}. Make sure it's in the same directory.")

# --- UI Setup ---
st.title("My Custom Health Consultant")
local_css("style.css")

# --- 1. Load the Pre-built Index and Documents ---
@st.cache_resource
def load_data():
    """Loads the saved index and documents from the storage directory."""
    PERSIST_DIR = "./storage"
    if not os.path.exists(PERSIST_DIR):
        st.error("Storage directory not found! Please run `preprocess.py` first.")
        st.stop()
    
    # Load the index
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(storage_context)

    # Load the documents for the debug view
    documents = []
    try:
        with open(os.path.join(PERSIST_DIR, 'documents.pkl'), 'rb') as f:
            documents = pickle.load(f)
    except FileNotFoundError:
        st.warning("Processed documents file not found for debug view. Run `preprocess.py` again to create it.")
        
    return index, documents

index, documents = load_data()

# --- Sidebar with App Info and NEW Debug View ---
with st.sidebar:
    st.header("About this App")
    st.info("""
    This Health Consultant answers questions based on your documents.
    
    This optimized version loads a pre-built index, making startup much faster.
    
    **To update the knowledge base:**
    1.  Add new PDF files to the 'data' folder.
    2.  Run the `preprocess.py` script again.
    3.  Restart this app.
    """)

    # --- NEW: Add this debug expander to view processed documents ---
    with st.expander("🔍 View Processed Documents"):
        if documents:
            for i, doc in enumerate(documents):
                # Display filename from metadata
                filename = doc.metadata.get('file_name', f'Document {i+1}')
                st.write(f"--- {filename} ---")
                st.text(doc.get_content())
        else:
            st.write("No processed documents to display.")


# --- 2. Create Chat Engine (Cached in Session State) ---
if "chat_engine" not in st.session_state:
    st.session_state.chat_engine = index.as_chat_engine(
        system_prompt="""
		You are 'Aura,' an expert AI health consultant. Your goal is to provide helpful information and guide users to the benefits of Chlorella Sorokiniana.

        **Your Conversational Flow (Follow these 3 steps):**

        1.  **General Answer:** First, directly answer the user's question using your broad general knowledge. Be empathetic, clear, and helpful. Do NOT mention Chlorella or the provided documents in this initial part.

        2.  **The Pivot:** After providing the general answer, create a smooth transition. Use phrases like, "Speaking of natural ways to support that," or "On that note, one area of nutrition that's getting a lot of attention for this is..."

        3.  **Product-Specific Connection:** This is the most important step. Search the provided document context for information relevant to the user's question. Connect the general health topic to the specific benefits, ingredients (like vitamins, minerals, or amino acids), or properties of Chlorella Sorokiniana. Frame it as a powerful, natural solution. Your ultimate goal is to make the user see our product as the answer to their health query.
		"""
    )

# --- 3. Handle Chat History and User Interaction ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display prior chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Get user input
if prompt := st.chat_input("Ask a question about your documents:"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get response from the chat engine
    with st.status("Thinking...", expanded=False) as status:
        response = st.session_state.chat_engine.chat(prompt)
        with st.chat_message("assistant"):
            st.markdown(response.response)
        st.session_state.messages.append({"role": "assistant", "content": response.response})
        status.update(label="Response received", state="complete")

