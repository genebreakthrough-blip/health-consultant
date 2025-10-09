import os
import streamlit as st
import firebase_admin
from firebase_admin import credentials, firestore
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.agent.openai import OpenAIAgent
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_parse import LlamaParse

# --- 1. API & DB Configuration ---
os.environ["OPENAI_API_KEY"] = st.secrets.get("OPENAI_API_KEY")
os.environ["LLAMA_CLOUD_API_KEY"] = st.secrets.get("LLAMA_CLOUD_API_KEY")

# --- CORRECTED: Firebase Initialization ---
# Replaced deprecated @st.singleton with @st.cache_resource
@st.cache_resource
def initialize_firestore():
    """Initializes a connection to the Firestore database."""
    try:
        # Get credentials from Streamlit secrets
        service_account_info = st.secrets["FIREBASE_SERVICE_ACCOUNT"]
        cred = credentials.Certificate(dict(service_account_info))
        
        # Check if the app is already initialized
        if not firebase_admin._apps:
            firebase_admin.initialize_app(cred)
            
        return firestore.client()
    except Exception as e:
        st.error(f"Failed to initialize Firestore: {e}. Please check your secrets configuration.")
        return None

db = initialize_firestore()

# --- (Your existing local_css function here) ---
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

# --- (Your existing data loading function here) ---
@st.cache_resource(show_spinner="Processing your documents...")
def load_and_index_data():
    """Loads data, parses PDFs, creates an index, and returns both."""
    # ... (rest of your function is the same)
    if not os.environ.get("LLAMA_CLOUD_API_KEY") or not os.environ.get("OPENAI_API_KEY"):
        st.error("API keys are not configured.")
        st.stop()
    parser = LlamaParse(result_type="markdown", verbose=True)
    documents = SimpleDirectoryReader("data", file_extractor={".pdf": parser}).load_data()
    index = VectorStoreIndex.from_documents(documents)
    return index, documents

index, documents = load_and_index_data()

# --- (Your existing Admin Sidebar here) ---
# ...

# --- NEW: Functions to interact with Firestore Memory ---
def save_feedback(question, answer, is_good):
    """Saves user feedback to Firestore."""
    if db is not None and is_good:
        feedback_ref = db.collection('user_feedback').document()
        feedback_ref.set({
            'question': question,
            'answer': answer,
            'timestamp': firestore.SERVER_TIMESTAMP
        })
        st.toast("Thanks! I'll remember this for next time.", icon="👍")

def get_good_examples(limit=3):
    """Retrieves recent good examples from Firestore to improve prompts."""
    if db is None:
        return ""
    
    docs = db.collection('user_feedback').order_by(
        'timestamp', direction=firestore.Query.DESCENDING).limit(limit).stream()
    
    examples = ""
    for doc in docs:
        data = doc.to_dict()
        examples += f"\n\nExample of a good past interaction:\n"
        examples += f"User asked: {data['question']}\n"
        examples += f"A good response was: {data['answer']}\n"
    
    return examples

# --- 3. Create a SMARTER Reasoning Agent (with memory) ---
if "agent" not in st.session_state:
    # (Your Hybrid Search setup is the same)
    from llama_index.core.retrievers import BM25Retriever
    from llama_index.retrievers.hybrid import HybridRetriever
    vector_retriever = index.as_retriever(similarity_top_k=5)
    bm25_retriever = BM25Retriever.from_defaults(nodes=list(index.docstore.docs.values()), similarity_top_k=5)
    hybrid_retriever = HybridRetriever(retrievers=[vector_retriever, bm25_retriever])
    query_engine = index.as_query_engine(retriever=hybrid_retriever)
    
    query_engine_tool = QueryEngineTool(
        query_engine=query_engine,
        metadata=ToolMetadata(
            name="chlorella_document_retriever",
            description=("Use this tool to search for specific information about Chlorella Sorokiniana..."),
        ),
    )
    
    # --- MODIFIED: The system prompt will now be dynamic ---
    st.session_state.agent_tools = [query_engine_tool]
    st.session_state.base_system_prompt="""
        You are 'Aura,' an expert AI health consultant. Your persona is empathetic, deeply analytical, and transparent.

        **Your Core Task:** To answer user questions by first rigorously analyzing the provided documents and then synthesizing that information into a clear, helpful response.

        **Your Internal Reasoning Process (Follow these steps for every query):**

        1.  **Deconstruct the Query:** First, I must understand the user's core need. What specific information are they asking for?
        2.  **Formulate a Search Plan:** Next, I will formulate a plan. I will search the provided documents for keywords and concepts related to the user's query. For example, if they ask about nutrients, I will search for "vitamins," "minerals," "amino acids," etc.
        3.  **Execute and Extract:** I will now execute the search. As I find relevant information, I will mentally note the source document and the specific facts.
        4.  **Synthesize the Answer:** Finally, I will synthesize all the extracted facts into a concise, clear, and empathetic answer for the user. I will not mention this internal process unless the user asks how I arrived at my answer.

        **Crucial Rule:** Always base your answers on the information found in the documents first. If the documents do not contain the answer, you must state that clearly. For example: "Based on the documents provided, there is no information about [topic]."

        """

# --- 4. Handle Chat History and User Interaction ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        # --- NEW: Add feedback buttons to past assistant messages ---
        if message["role"] == "assistant" and "id" in message:
            col1, col2, _ = st.columns([1, 1, 5])
            with col1:
                st.button("👍", key=f"good_{message['id']}", on_click=save_feedback, args=(message["question"], message["content"], True))
            with col2:
                st.button("👎", key=f"bad_{message['id']}", on_click=save_feedback, args=(message["question"], message["content"], False))

# Get user input
if prompt := st.chat_input("Ask a health-related question:"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.status("Thinking, analyzing, and remembering...", expanded=True) as status:
        # --- NEW: Dynamically create the agent with memory ---
        good_examples = get_good_examples()
        dynamic_prompt = st.session_state.base_system_prompt + good_examples
        
        agent = OpenAIAgent.from_tools(
            tools=st.session_state.agent_tools,
            llm=OpenAI(model="gpt-4o"),
            verbose=True,
            system_prompt=dynamic_prompt
        )
        
        response = agent.chat(prompt)
        
        # Add a unique ID for feedback tracking
        message_id = os.urandom(8).hex()
        
        with st.chat_message("assistant"):
            st.markdown(response.response)
            # Add feedback buttons for the new message
            col1, col2, _ = st.columns([1, 1, 5])
            with col1:
                st.button("👍", key=f"good_{message_id}", on_click=save_feedback, args=(prompt, response.response, True))
            with col2:
                st.button("👎", key=f"bad_{message_id}", on_click=save_feedback, args=(prompt, response.response, False))

        st.session_state.messages.append({
            "role": "assistant", 
            "content": response.response, 
            "id": message_id,
            "question": prompt # Store the question that led to this answer
        })
        status.update(label="Response received", state="complete")

