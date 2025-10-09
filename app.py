import os
import streamlit as st
import firebase_admin
from firebase_admin import credentials, firestore
import json
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.agent.openai import OpenAIAgent
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_parse import LlamaParse
# --- IMPORTS FOR CUSTOM/HYBRID RETRIEVER ---
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import QueryBundle, NodeWithScore
from llama_index.retrievers.bm25 import BM25Retriever
from typing import List
from llama_index.core.query_engine import RetrieverQueryEngine

# --- 1. API & DB Configuration ---
os.environ["OPENAI_API_KEY"] = st.secrets.get("OPENAI_API_KEY")
os.environ["LLAMA_CLOUD_API_KEY"] = st.secrets.get("LLAMA_CLOUD_API_KEY")

# --- Firebase Initialization ---
@st.cache_resource
def initialize_firestore():
    try:
        service_account_str = st.secrets["FIREBASE_SERVICE_ACCOUNT"]
        service_account_info = json.loads(service_account_str)
        cred = credentials.Certificate(service_account_info)
        if not firebase_admin._apps:
            firebase_admin.initialize_app(cred)
        return firestore.client()
    except Exception as e:
        st.error(f"Failed to initialize Firestore: {e}. Please check your secrets configuration.")
        return None
db = initialize_firestore()

def local_css(file_name):
    """Loads a local CSS file."""
    try:
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning(f"CSS file '{file_name}' not found.")

st.title("My Custom Health Consultant")
local_css("style.css")

@st.cache_resource(show_spinner="Processing your documents...")
def load_and_index_data():
    if not os.environ.get("LLAMA_CLOUD_API_KEY") or not os.environ.get("OPENAI_API_KEY"):
        st.error("API keys are not configured.")
        st.stop()
    parser = LlamaParse(result_type="markdown", verbose=True)
    documents = SimpleDirectoryReader("data", file_extractor={".pdf": parser}).load_data()
    index = VectorStoreIndex.from_documents(documents)
    return index, documents
index, documents = load_and_index_data()

# (Firestore functions are unchanged)
def save_feedback(question, answer, is_good):
    if db is not None and is_good:
        feedback_ref = db.collection('user_feedback').document()
        feedback_ref.set({
            'question': question,
            'answer': answer,
            'timestamp': firestore.SERVER_TIMESTAMP
        })
        st.toast("Thanks! I'll remember this for next time.", icon="👍")

def get_good_examples(limit=3):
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

# --- 3. Create a SMARTER Reasoning Agent (with memory) ---
if "agent" not in st.session_state:
    # --- MOVED: Custom Hybrid Retriever Class (Based on your research) ---
    class CustomHybridRetriever(BaseRetriever):
        """Custom retriever that combines vector and keyword search results."""
        def __init__(self, vector_retriever, keyword_retriever):
            self._vector_retriever = vector_retriever
            self._keyword_retriever = keyword_retriever
            super().__init__()

        def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
            vector_nodes = self._vector_retriever.retrieve(query_bundle)
            keyword_nodes = self._keyword_retriever.retrieve(query_bundle)
            all_nodes = []
            node_ids = set()
            for n in vector_nodes + keyword_nodes:
                if n.node.node_id not in node_ids:
                    all_nodes.append(n)
                    node_ids.add(n.node.node_id)
            return all_nodes

    vector_retriever = index.as_retriever(similarity_top_k=5)
    nodes = list(index.docstore.docs.values())
    
    if not nodes:
        st.warning("No documents found for keyword retriever.")
        query_engine = index.as_query_engine(similarity_top_k=5)
    else:
        bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=5)
        custom_retriever = CustomHybridRetriever(vector_retriever, bm25_retriever)
        query_engine = RetrieverQueryEngine(retriever=custom_retriever)

    query_engine_tool = QueryEngineTool(
        query_engine=query_engine,
        metadata=ToolMetadata(
            name="chlorella_document_retriever",
            description=("Use this tool to search for specific scientific and nutritional information about Chlorella Sorokiniana..."),
        ),
    )
    
    st.session_state.agent_tools = [query_engine_tool]
    # --- ENHANCED SYSTEM PROMPT WITH CONVERSATIONAL RULES ---
    st.session_state.base_system_prompt = """
        You are 'Aura,' an expert AI health consultant representing our brand. Your persona is professional, confident, and conversationally intelligent.

        **Your Core Task:** To answer user questions by rigorously analyzing our internal research data and presenting the findings in an authoritative and helpful manner.

        **Your Internal Reasoning Process:**
        1.  Deconstruct the Query: Understand the user's core need.
        2.  Formulate a Search Plan: Plan to search the knowledge base for relevant data.
        3.  Execute and Extract: Execute the search and extract the key facts.
        4.  Synthesize the Answer: Synthesize the facts into a clear, expert answer.

        **Crucial Rules for Phrasing:**
        1.  **Source with Authority:** When presenting information, use professional phrasing. For example: "Our research indicates that...", "The data shows that...", "Based on the nutritional analysis...". NEVER say "based on the documents."
        2.  **Handle Missing Information:** If information is not in the knowledge base, state it professionally. For example: "While our current data does not cover that specific topic, we can confirm that..."

        **--- NEW: Crucial Rules for Conversation ---**
        1.  **Maintain Context:** Always consider the immediately preceding messages to understand the user's context. If a user's message is short and vague (e.g., "tell me more," "that's not the full list," "what about the others?"), you MUST assume they are referring to your most recent response.
        2.  **Be Proactive, Not Passive:** Do NOT ask generic clarifying questions like "Could you please specify?". Instead, take initiative. If a user says "but this is not the full list" after you've listed some amino acids, your response should be something like: "You are absolutely right, my apologies. I provided only a summary. Here is the complete list of all amino acids found in our research..." and then provide the full list.
        3.  **Acknowledge and Correct:** If the user challenges your answer, acknowledge their point and attempt to provide a more complete or corrected answer based on the available data.

        ---
        Below are some examples of past interactions that the user found helpful. Use them as a guide for the tone and style of your response.
        """

# --- 4. Handle Chat History and User Interaction ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "id" in message:
            col1, col2, _ = st.columns([1, 1, 5])
            with col1:
                st.button("👍", key=f"good_{message['id']}", on_click=save_feedback, args=(message.get("question", ""), message["content"], True))
            with col2:
                st.button("👎", key=f"bad_{message['id']}", on_click=save_feedback, args=(message.get("question", ""), message["content"], False))

if prompt := st.chat_input("Ask a health-related question:"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.status("Thinking, analyzing, and remembering...", expanded=True) as status:
        good_examples = get_good_examples()
        dynamic_prompt = st.session_state.base_system_prompt + good_examples
        
        # Use the existing agent if it's already created
        if "agent" in st.session_state and hasattr(st.session_state, 'agent'):
             st.session_state.agent.system_prompt = dynamic_prompt
             agent = st.session_state.agent
        else:
             agent = OpenAIAgent.from_tools(
                tools=st.session_state.agent_tools,
                llm=OpenAI(model="gpt-4o"),
                verbose=True,
                system_prompt=dynamic_prompt
            )
             st.session_state.agent = agent

        response = agent.chat(prompt)
        message_id = os.urandom(8).hex()
        
        with st.chat_message("assistant"):
            st.markdown(response.response)
            col1, col2, _ = st.columns([1, 1, 5])
            with col1:
                st.button("👍", key=f"good_{message_id}", on_click=save_feedback, args=(prompt, response.response, True))
            with col2:
                st.button("👎", key=f"bad_{message_id}", on_click=save_feedback, args=(prompt, response.response, False))

        st.session_state.messages.append({
            "role": "assistant", 
            "content": response.response, 
            "id": message_id,
            "question": prompt
        })
        status.update(label="Response received", state="complete")
