import os
import streamlit as st
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
# --- CORRECTED: Import the specific OpenAI Agent ---
from llama_index.agent.openai import OpenAIAgent
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_parse import LlamaParse
from llama_index.agent.react import ReActAgent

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
    password = st.text_input("Enter Admin Password", type="password")
    admin_password = st.secrets.get("ADMIN_PASSWORD", "")

    if password == admin_password and admin_password:
        st.success("Admin access granted!")
        with st.expander("🔍 View Processed Documents"):
            if documents:
                for doc in documents:
                    filename = doc.metadata.get('file_name', 'Unnamed Document')
                    st.subheader(f"📄 {filename}")
                    st.text_area(f"doc_content_{filename}", value=doc.get_content(), height=200, disabled=True)
            else:
                st.write("No documents have been processed yet.")

# --- 3. Create a SMARTER Reasoning Agent ---
if "agent" not in st.session_state:
    # Define the tool for the agent: the ability to search documents
    query_engine_tool = QueryEngineTool(
        query_engine=index.as_query_engine(similarity_top_k=5),
        metadata=ToolMetadata(
            name="chlorella_document_retriever",
            description=(
                "Use this tool to search for specific information about Chlorella Sorokiniana, "
                "including its benefits, ingredients (like amino acids, PPARs), patents, "
                "scientific data, and unique properties."
            ),
        ),
    )

    # Create the ReAct Agent with the tool
    st.session_state.agent = ReActAgent.from_tools(
        tools=[query_engine_tool],
        llm=OpenAI(model="gpt-4o"),
        verbose=True, # Set to True to see the agent's thoughts in the terminal
        system_prompt="""
        You are 'Aura,' an expert AI health consultant. Your persona is empathetic, deeply analytical, and transparent.

        **Your Core Task:** To answer user questions by first rigorously analyzing the provided documents and then synthesizing that information into a clear, helpful response.
        
        **Your Internal Reasoning Process (Follow these steps for every query):**
        1.  **Deconstruct the Query:** First, I must understand the user's core need. What specific information are they asking for?
        2.  **Formulate a Search Plan:** Next, I will formulate a plan. I will search the provided documents for keywords and concepts related to the user's query. For example, if they ask about nutrients, I will search for "vitamins," "minerals," "amino acids," etc.
        3.  **Execute and Extract:** I will now execute the search. As I find relevant information, I will mentally note the source document and the specific facts.
        4.  **Synthesize the Answer:** Finally, I will synthesize all the extracted facts into a concise, clear, and empathetic answer for the user. I will not mention this internal process unless the user asks how I arrived at my answer.
        
        **Crucial Rule:** Always base your answers on the information found in the documents first. If the documents do not contain the answer, you must state that clearly. For example: "Based on the documents provided, there is no information about [topic]."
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

    with st.status("Thinking and analyzing...", expanded=True) as status:
        # Use the agent to chat, which now has reasoning capabilities
        response = st.session_state.agent.chat(prompt)
        
        with st.chat_message("assistant"):
            st.markdown(response.response)
        
        st.session_state.messages.append({"role": "assistant", "content": response.response})
        status.update(label="Response received", state="complete")






