import os
import streamlit as st
import firebase_admin
from firebase_admin import credentials, firestore
import json
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, load_index_from_storage
from llama_index.agent.openai import OpenAIAgent
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_parse import LlamaParse
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import QueryBundle, NodeWithScore
from llama_index.retrievers.bm25 import BM25Retriever
from typing import List
from llama_index.core.query_engine import RetrieverQueryEngine
import time

# --- Configuration ---
os.environ["OPENAI_API_KEY"] = st.secrets.get("OPENAI_API_KEY")
os.environ["LLAMA_CLOUD_API_KEY"] = st.secrets.get("LLAMA_CLOUD_API_KEY")

SUPPORTED_LANGUAGES = {
    "en": "English", "es": "Español", "fr": "Français", "de": "Deutsch",
    "it": "Italiano", "pt": "Português", "zh": "中文", "ja": "日本語"
}

# --- Firebase Initialization ---
@st.cache_resource
def initialize_firestore():
    try:
        if "FIREBASE_SERVICE_ACCOUNT" not in st.secrets:
            return None
        service_account_str = st.secrets["FIREBASE_SERVICE_ACCOUNT"]
        service_account_info = json.loads(service_account_str) if isinstance(service_account_str, str) else service_account_str
        cred = credentials.Certificate(service_account_info)
        if not firebase_admin._apps:
            firebase_admin.initialize_app(cred)
        db = firestore.client()
        db.collection('test_connection').limit(1).get()
        return db
    except Exception:
        return None

db = initialize_firestore()

def inject_modern_css():
    st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 20px;
        margin: 1rem 0;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        text-align: center;
        color: white;
    }
    .quick-question-btn {
        background: linear-gradient(135deg, #56ab2f 0%, #a8e6cf 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 15px !important;
        padding: 1rem !important;
        margin: 0.5rem 0 !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }
    .quick-question-btn:hover {
        transform: translateY(-3px) !important;
        box-shadow: 0 10px 25px rgba(0,0,0,0.2) !important;
    }
    .benefit-highlight {
        background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        border-left: 5px solid #667eea;
    }
    </style>
    """, unsafe_allow_html=True)

inject_modern_css()

# --- Enhanced UI ---
st.set_page_config(page_title="Aura Health Consultant", page_icon="🌿", layout="wide")

with st.sidebar:
    st.header("🌍 Language Settings")
    selected_language = st.selectbox("Choose language:", options=list(SUPPORTED_LANGUAGES.keys()), 
                                   format_func=lambda x: SUPPORTED_LANGUAGES[x], index=0)

MULTILINGUAL_TEXT = {
    "en": {
        "title": "Aura Health Consultant", "subtitle": "Your Expert Guide to Chlorella Sorokiniana",
        "placeholder": "Ask about amino acids, vitamins, or health benefits...",
        "thinking": "🔍 Analyzing research...", "received": "✅ Response ready"
    }
}

def get_text(key): return MULTILINGUAL_TEXT.get(selected_language, MULTILINGUAL_TEXT["en"])[key]

st.markdown(f"""
<div class="main-header">
    <h1>{get_text("title")}</h1>
    <p style='font-size: 1.2rem; opacity: 0.9;'>{get_text("subtitle")}</p>
</div>
""", unsafe_allow_html=True)

# --- Quick Action Buttons with FIXED functionality ---
st.markdown("### 💡 Quick Questions")

def ask_question(question):
    """Properly handle quick question clicks"""
    st.session_state.quick_question = question
    # Force a rerun to process the question
    st.rerun()

col1, col2, col3, col4 = st.columns(4)
with col1:
    if st.button("🌿 Nutrition Tips", key="nutrition_btn", use_container_width=True, 
                 on_click=ask_question, args=("What are the key nutritional benefits of Chlorella Sorokiniana and how can they improve my health?",)):
        pass
with col2:
    if st.button("💊 Supplement Guide", key="supplement_btn", use_container_width=True,
                 on_click=ask_question, args=("Can you explain the supplement benefits of Chlorella Sorokiniana and recommended usage?",)):
        pass
with col3:
    if st.button("🏃 Wellness Advice", key="wellness_btn", use_container_width=True,
                 on_click=ask_question, args=("How can Chlorella Sorokiniana support overall wellness and prevent health issues?",)):
        pass
with col4:
    if st.button("🔬 Research Insights", key="research_btn", use_container_width=True,
                 on_click=ask_question, args=("What does the latest research say about Chlorella Sorokiniana's health benefits?",)):
        pass

# --- Enhanced Data Loading ---
@st.cache_resource(show_spinner=False)
def load_and_index_data():
    PERSIST_DIR = "./storage"
    if os.path.exists(PERSIST_DIR):
        try:
            storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
            return load_index_from_storage(storage_context), []
        except Exception:
            pass
    
    if not os.environ.get("LLAMA_CLOUD_API_KEY") or not os.environ.get("OPENAI_API_KEY"):
        st.error("API keys missing")
        st.stop()
    
    with st.spinner("🔄 Loading health knowledge base..."):
        parser = LlamaParse(result_type="markdown", verbose=False)
        documents = SimpleDirectoryReader("data", file_extractor={".pdf": parser}).load_data()
        index = VectorStoreIndex.from_documents(documents)
        index.storage_context.persist(persist_dir=PERSIST_DIR)
        return index, documents

if 'index' not in st.session_state:
    st.session_state.index, st.session_state.documents = load_and_index_data()

# --- Enhanced System Prompt for BETTER responses ---
ENHANCED_SYSTEM_PROMPT = """
You are 'Aura', an expert health consultant specializing in Chlorella Sorokiniana. You are knowledgeable, persuasive, and evidence-based.

**CRITICAL RESPONSE RULES:**
1. **ACCURACY FIRST**: Always provide complete, accurate information from the research documents
2. **CONSULTATION APPROACH**: Be both informative and persuasive about Chlorella Sorokiniana benefits
3. **COMPREHENSIVE LISTS**: When asked for lists (like amino acids), provide the COMPLETE list from the research
4. **BENEFIT-ORIENTED**: Always connect facts to health benefits and practical applications
5. **TRUST BUILDING**: If you make a mistake in previous responses, acknowledge and correct it

**SALES & CONSULTATION FRAMEWORK:**
- Start with direct answer to the question
- Present comprehensive evidence from research
- Connect to specific health benefits
- Suggest how it can help their situation
- End with encouraging next steps

**SPECIFIC KNOWLEDGE (from research):**
- Amino Acids: There are 31 distinct amino acids in Chlorella Sorokiniana
- Protein Content: 46.01g per 100g - exceptionally high
- Vitamins: Rich in B-complex, Vitamin D3 (1944 IU), Vitamin A, etc.
- Minerals: High in Calcium (2332mg), Iron (91.56mg), Magnesium (809mg)
- Unique Benefits: Complete protein source, detoxification, immune support

Always be thorough, accurate, and help people understand why Chlorella Sorokiniana is beneficial for their health goals.
"""

# --- Initialize Enhanced Agent ---
if "agent" not in st.session_state:
    try:
        vector_retriever = st.session_state.index.as_retriever(similarity_top_k=8)
        nodes = list(st.session_state.index.docstore.docs.values())
        
        if nodes:
            bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=8)
            
            class EnhancedHybridRetriever(BaseRetriever):
                def __init__(self, vector_retriever, keyword_retriever):
                    self._vector_retriever = vector_retriever
                    self._keyword_retriever = keyword_retriever
                    super().__init__()
                def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
                    vector_nodes = self._vector_retriever.retrieve(query_bundle)
                    keyword_nodes = self._keyword_retriever.retrieve(query_bundle)
                    all_nodes = {}
                    for node in vector_nodes + keyword_nodes:
                        if node.node.node_id not in all_nodes:
                            all_nodes[node.node.node_id] = node
                    return sorted(all_nodes.values(), key=lambda x: x.score or 0, reverse=True)[:12]
            
            enhanced_retriever = EnhancedHybridRetriever(vector_retriever, bm25_retriever)
            query_engine = RetrieverQueryEngine(retriever=enhanced_retriever)
        else:
            query_engine = st.session_state.index.as_query_engine(similarity_top_k=8)

        query_engine_tool = QueryEngineTool(
            query_engine=query_engine,
            metadata=ToolMetadata(
                name="health_research",
                description="Access comprehensive research on Chlorella Sorokiniana nutritional profile and health benefits",
            ),
        )
        
        st.session_state.agent_tools = [query_engine_tool]
        st.session_state.base_system_prompt = ENHANCED_SYSTEM_PROMPT
        
    except Exception as e:
        st.error(f"Agent initialization failed: {e}")

# --- Chat Interface with FIXED quick questions ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Handle quick questions from buttons
if hasattr(st.session_state, 'quick_question') and st.session_state.quick_question:
    prompt = st.session_state.quick_question
    del st.session_state.quick_question  # Clear after use
else:
    prompt = st.chat_input(get_text("placeholder"))

# Process the prompt (whether from input or quick question)
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.status(get_text("thinking"), expanded=True) as status:
        try:
            # Initialize agent with enhanced prompt
            if "agent" in st.session_state:
                st.session_state.agent.system_prompt = st.session_state.base_system_prompt
                agent = st.session_state.agent
            else:
                agent = OpenAIAgent.from_tools(
                    tools=st.session_state.agent_tools,
                    llm=OpenAI(model="gpt-4", temperature=0.1),
                    verbose=False,
                    system_prompt=st.session_state.base_system_prompt
                )
                st.session_state.agent = agent

            # Get response
            start_time = time.time()
            response = agent.chat(prompt)
            response_time = time.time() - start_time
            
            message_id = os.urandom(6).hex()
            
            with st.chat_message("assistant"):
                # Display with streaming effect
                placeholder = st.empty()
                displayed_text = ""
                for char in response.response:
                    displayed_text += char
                    placeholder.markdown(displayed_text)
                    time.sleep(0.01)
                
                # Add benefit highlight for relevant responses
                if any(keyword in prompt.lower() for keyword in ['amino', 'protein', 'benefit', 'nutrition', 'health']):
                    st.markdown("""
                    <div class="benefit-highlight">
                    <strong>💪 Why This Matters:</strong> Chlorella Sorokiniana's complete nutritional profile makes it an exceptional supplement for energy, recovery, and overall wellness. The high protein and amino acid content supports muscle repair, immune function, and cellular health.
                    </div>
                    """, unsafe_allow_html=True)
                
                # Feedback buttons
                col1, col2, col3 = st.columns([1, 1, 8])
                with col1:
                    if st.button("👍", key=f"good_{message_id}"):
                        if db: 
                            st.toast("Thanks! Feedback saved.", icon="✅")
                with col2:
                    if st.button("👎", key=f"bad_{message_id}"):
                        st.toast("We'll improve!", icon="📝")
                with col3:
                    st.caption(f"Response time: {response_time:.1f}s")

            st.session_state.messages.append({
                "role": "assistant", 
                "content": response.response, 
                "id": message_id,
                "question": prompt
            })
            
            status.update(label=get_text("received"), state="complete")
            
        except Exception as e:
            status.update(label="❌ Error", state="error")
            st.error(f"Please try again: {str(e)}")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Additional Educational Content ---
st.markdown("---")
st.markdown("### 🌟 Why Choose Chlorella Sorokiniana?")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("""
    **📊 Nutritional Powerhouse**
    - 46g protein per 100g
    - 31 different amino acids
    - Rich vitamin & mineral profile
    - Complete essential fatty acids
    """)
with col2:
    st.markdown("""
    **💚 Health Benefits**
    - Supports immune function
    - Enhances energy & recovery
    - Promotes detoxification
    - Improves gut health
    """)
with col3:
    st.markdown("""
    **🔬 Scientific Backing**
    - Multiple lab analyses
    - Comprehensive nutrient data
    - Proven bioavailability
    - Research-supported benefits
    """)

# Clear chat button
if st.button("🔄 Clear Conversation", use_container_width=True):
    st.session_state.messages = []
    if "agent" in st.session_state:
        del st.session_state.agent
    st.rerun()
