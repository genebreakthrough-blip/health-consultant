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
# --- IMPORTS FOR CUSTOM/HYBRID RETRIEVER ---
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import QueryBundle, NodeWithScore
from llama_index.retrievers.bm25 import BM25Retriever
from typing import List
from llama_index.core.query_engine import RetrieverQueryEngine
import time
from datetime import datetime
import asyncio

# --- Enhanced Configuration ---
os.environ["OPENAI_API_KEY"] = st.secrets.get("OPENAI_API_KEY")
os.environ["LLAMA_CLOUD_API_KEY"] = st.secrets.get("LLAMA_CLOUD_API_KEY")

# Supported languages
SUPPORTED_LANGUAGES = {
    "en": "English",
    "es": "Español",
    "fr": "Français", 
    "de": "Deutsch",
    "it": "Italiano",
    "pt": "Português",
    "zh": "中文",
    "ja": "日本語",
    "ko": "한국어",
    "ru": "Русский",
    "ar": "العربية",
    "hi": "हिन्दी"
}

# --- Firebase Initialization with Better Error Handling ---
@st.cache_resource
def initialize_firestore():
    try:
        if "FIREBASE_SERVICE_ACCOUNT" not in st.secrets:
            st.warning("Firebase credentials not found in secrets. Feedback features will be disabled.")
            return None
            
        service_account_str = st.secrets["FIREBASE_SERVICE_ACCOUNT"]
        
        if isinstance(service_account_str, str):
            service_account_info = json.loads(service_account_str)
        else:
            service_account_info = service_account_str
            
        cred = credentials.Certificate(service_account_info)
        
        if not firebase_admin._apps:
            firebase_admin.initialize_app(cred)
        
        db = firestore.client()
        db.collection('test_connection').limit(1).get()
        
        return db
        
    except Exception as e:
        st.warning(f"Firestore initialization failed: {e}. Feedback features will be disabled.")
        return None

db = initialize_firestore()

def inject_modern_css():
    """Inject modern CSS styles"""
    st.markdown("""
    <style>
    /* Modern CSS Reset and Base */
    * {
        margin: 0;
        padding: 0;
        box-sizing: border-box;
    }
    
    /* Main App Styling */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        min-height: 100vh;
    }
    
    /* Modern Header */
    .main-header {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        padding: 2rem;
        border-radius: 20px;
        margin: 1rem 0;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        text-align: center;
        border: 1px solid rgba(255,255,255,0.2);
        backdrop-filter: blur(10px);
    }
    
    .main-header h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    /* Modern Sidebar */
    .css-1d391kg, .css-1lcbmhc {
        background: linear-gradient(180deg, #2c3e50 0%, #3498db 100%) !important;
    }
    
    .sidebar .sidebar-content {
        background: transparent !important;
    }
    
    /* Chat Messages */
    .stChatMessage {
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 20px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        border: 1px solid rgba(255,255,255,0.1);
        backdrop-filter: blur(10px);
    }
    
    .stChatMessage[data-testid="user"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        margin-left: 3rem;
    }
    
    .stChatMessage[data-testid="assistant"] {
        background: rgba(255, 255, 255, 0.9);
        margin-right: 3rem;
    }
    
    /* Modern Input */
    .stChatInput {
        background: rgba(255, 255, 255, 0.1) !important;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.2) !important;
        border-radius: 25px !important;
        padding: 1rem !important;
    }
    
    .stChatInput input {
        background: transparent !important;
        color: white !important;
    }
    
    .stChatInput input::placeholder {
        color: rgba(255,255,255,0.7) !important;
    }
    
    /* Buttons */
    .stButton button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 25px !important;
        padding: 0.5rem 1.5rem !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 10px 20px rgba(0,0,0,0.2) !important;
    }
    
    /* Cards and Expanders */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border-radius: 10px !important;
    }
    
    /* Metrics */
    .stMetric {
        background: rgba(255, 255, 255, 0.1) !important;
        padding: 1rem !important;
        border-radius: 15px !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
        backdrop-filter: blur(10px);
    }
    
    /* Progress Bars */
    .stProgress > div > div {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    }
    
    /* Mobile Responsiveness */
    @media (max-width: 768px) {
        .stChatMessage[data-testid="user"],
        .stChatMessage[data-testid="assistant"] {
            margin-left: 1rem;
            margin-right: 1rem;
        }
        
        .main-header h1 {
            font-size: 2rem;
        }
    }
    
    /* Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(255,255,255,0.1);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
    }
    
    /* Loading Animation */
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }
    
    .loading-float {
        animation: float 2s ease-in-out infinite;
    }
    
    /* Glass Morphism Effect */
    .glass-effect {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 20px;
    }
    
    /* Status Indicators */
    .status-success {
        background: linear-gradient(135deg, #56ab2f 0%, #a8e6cf 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 600;
    }
    
    .status-warning {
        background: linear-gradient(135deg, #f7971e 0%, #ffd200 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 600;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize Modern CSS
inject_modern_css()

# --- Enhanced UI with Language Support ---
st.set_page_config(
    page_title="Aura Health Consultant",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Modern sidebar with gradient
with st.sidebar:
    st.markdown("""
    <div style='text-align: center; padding: 1rem;'>
        <h2 style='color: white; margin-bottom: 2rem;'>🌍 Aura Health</h2>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="glass-effect" style="padding: 1rem; margin-bottom: 2rem;">', unsafe_allow_html=True)
    st.header("🎯 Language Settings")
    selected_language = st.selectbox(
        "Choose your language:",
        options=list(SUPPORTED_LANGUAGES.keys()),
        format_func=lambda x: SUPPORTED_LANGUAGES[x],
        index=0,
        key="language_selector"
    )
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="glass-effect" style="padding: 1rem; margin-bottom: 2rem;">', unsafe_allow_html=True)
    st.header("🔐 Admin Controls")
    password = st.text_input("Enter Admin Password", type="password", key="admin_pw")
    admin_password = st.secrets.get("ADMIN_PASSWORD", "")
    
    if password == admin_password and admin_password:
        st.markdown('<div class="status-success">Admin access granted!</div>', unsafe_allow_html=True)
        with st.expander("📊 View Processed Documents"):
            if 'documents' in st.session_state and st.session_state.documents:
                for i, doc in enumerate(st.session_state.documents):
                    filename = doc.metadata.get('file_name', 'Unnamed Document')
                    with st.expander(f"📄 {filename}"):
                        st.text_area(f"Content", value=doc.get_content()[:1000] + "..." if len(doc.get_content()) > 1000 else doc.get_content(), height=200, key=f"doc_{i}")
            else:
                st.write("No documents processed yet.")
    st.markdown('</div>', unsafe_allow_html=True)

# Show Firestore status
if db is None:
    st.markdown("""
    <div class='glass-effect' style='padding: 1rem; margin: 1rem 0;'>
        <div class='status-warning'>⚠️ Feedback system is currently disabled. Your interactions won't be saved.</div>
    </div>
    """, unsafe_allow_html=True)

# Multilingual titles and prompts
MULTILINGUAL_TEXT = {
    "en": {
        "title": "Aura Health Consultant",
        "subtitle": "Your AI-Powered Health Assistant",
        "placeholder": "Ask about nutrition, supplements, or health...",
        "thinking": "🔍 Analyzing your question...",
        "received": "✅ Response ready",
        "thanks": "👍 Thanks for your feedback!",
        "loading": "⚡ Loading your health knowledge base..."
    },
    "es": {
        "title": "Consultor de Salud Aura",
        "subtitle": "Tu Asistente de Salud con IA",
        "placeholder": "Pregunta sobre nutrición, suplementos o salud...",
        "thinking": "🔍 Analizando tu pregunta...",
        "received": "✅ Respuesta lista",
        "thanks": "👍 ¡Gracias por tu feedback!",
        "loading": "⚡ Cargando tu base de conocimiento de salud..."
    },
    "fr": {
        "title": "Conseiller en Santé Aura",
        "subtitle": "Votre Assistant Santé Propulsé par l'IA",
        "placeholder": "Demandez sur la nutrition, les suppléments ou la santé...",
        "thinking": "🔍 Analyse de votre question...",
        "received": "✅ Réponse prête",
        "thanks": "👍 Merci pour votre feedback !",
        "loading": "⚡ Chargement de votre base de connaissances santé..."
    }
}

def get_text(key):
    """Get multilingual text based on selected language"""
    lang_data = MULTILINGUAL_TEXT.get(selected_language, MULTILINGUAL_TEXT["en"])
    return lang_data.get(key, MULTILINGUAL_TEXT["en"][key])

# Modern Header
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.markdown(f"""
    <div class="main-header">
        <h1>{get_text("title")}</h1>
        <p style='color: #666; font-size: 1.2rem;'>{get_text("subtitle")}</p>
    </div>
    """, unsafe_allow_html=True)

# --- OPTIMIZED Data Loading with Caching ---
@st.cache_resource(show_spinner=False)
def load_and_index_data():
    """Optimized data loading with persistent storage"""
    PERSIST_DIR = "./storage"
    
    if not os.environ.get("LLAMA_CLOUD_API_KEY") or not os.environ.get("OPENAI_API_KEY"):
        st.error("🔑 API keys are not configured.")
        st.stop()
    
    # Try to load from storage first
    if os.path.exists(PERSIST_DIR):
        try:
            with st.spinner("🔄 Loading cached knowledge base..."):
                storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
                index = load_index_from_storage(storage_context)
                documents = []  # We don't need documents after indexing
                st.success("✅ Loaded cached knowledge base!")
                return index, documents
        except Exception as e:
            st.warning(f"⚠️ Could not load cached index: {e}. Rebuilding...")
    
    # Build new index
    with st.spinner(get_text("loading")):
        try:
            # Use faster parsing with lower quality if needed
            parser = LlamaParse(
                result_type="markdown", 
                verbose=False,  # Disable verbose to speed up
                num_workers=2,  # Use multiple workers if available
            )
            
            # Load documents
            documents = SimpleDirectoryReader(
                "data", 
                file_extractor={".pdf": parser},
                filename_as_id=True  # Faster indexing
            ).load_data()
            
            # Create index with optimized settings
            index = VectorStoreIndex.from_documents(
                documents,
                show_progress=True  # Show progress bar
            )
            
            # Persist index for future runs
            index.storage_context.persist(persist_dir=PERSIST_DIR)
            st.success("✅ Knowledge base built and cached!")
            return index, documents
            
        except Exception as e:
            st.error(f"❌ Error loading documents: {e}")
            # Create empty index as fallback
            from llama_index.core import Document
            documents = [Document(text="No documents available.")]
            index = VectorStoreIndex.from_documents(documents)
            return index, documents

# Load data with progress indication
if 'index' not in st.session_state or 'documents' not in st.session_state:
    with st.container():
        st.markdown("""
        <div class='glass-effect' style='padding: 2rem; text-align: center; margin: 2rem 0;'>
            <h3>🚀 Initializing Your Health Assistant</h3>
            <p>Loading advanced AI capabilities...</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.session_state.index, st.session_state.documents = load_and_index_data()

# --- Optimized Firebase Functions ---
def save_feedback(question, answer, is_good, user_language='en'):
    if db is None:
        return
    
    try:
        if is_good:
            feedback_ref = db.collection('user_feedback').document()
            feedback_ref.set({
                'question': question,
                'answer': answer,
                'language': user_language,
                'timestamp': firestore.SERVER_TIMESTAMP
            })
            st.toast(get_text("thanks"), icon="✅")
    except Exception:
        pass

def get_good_examples(limit=2, language_filter=None):  # Reduced limit for speed
    if db is None:
        return ""
    
    try:
        query = db.collection('user_feedback').order_by('timestamp', direction=firestore.Query.DESCENDING)
        
        if language_filter:
            query = query.where('language', '==', language_filter)
        
        docs = query.limit(limit).stream()
        
        examples = ""
        for doc in docs:
            data = doc.to_dict()
            examples += f"\nPrevious good interaction:\nUser: {data.get('question', 'Unknown')}\nResponse: {data.get('answer', 'Unknown')}\n"
        
        return examples
        
    except Exception:
        return ""

# --- Optimized Hybrid Retriever ---
class OptimizedHybridRetriever(BaseRetriever):
    """Optimized hybrid retriever for speed"""
    def __init__(self, vector_retriever, keyword_retriever):
        self._vector_retriever = vector_retriever
        self._keyword_retriever = keyword_retriever
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        try:
            # Parallel retrieval (conceptual - actual parallelization needs async)
            vector_nodes = self._vector_retriever.retrieve(query_bundle)
            keyword_nodes = self._keyword_retriever.retrieve(query_bundle)
            
            # Efficient deduplication
            all_nodes = {}
            for node in vector_nodes:
                all_nodes[node.node.node_id] = node
                if node.score:
                    node.score *= 1.1  # Boost vector results
            
            for node in keyword_nodes:
                if node.node.node_id in all_nodes and all_nodes[node.node.node_id].score:
                    all_nodes[node.node.node_id].score += 0.2
                else:
                    all_nodes[node.node.node_id] = node
            
            return sorted(all_nodes.values(), key=lambda x: x.score or 0, reverse=True)[:8]  # Reduced from 10
            
        except Exception:
            return self._vector_retriever.retrieve(query_bundle)[:8]

# --- Initialize Optimized Agent ---
if "agent" not in st.session_state:
    try:
        # Create optimized retrievers
        vector_retriever = st.session_state.index.as_retriever(similarity_top_k=5)  # Reduced from 7
        nodes = list(st.session_state.index.docstore.docs.values())
        
        if nodes and len(nodes) > 0:
            bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=5)
            optimized_retriever = OptimizedHybridRetriever(vector_retriever, bm25_retriever)
            query_engine = RetrieverQueryEngine(retriever=optimized_retriever)
        else:
            query_engine = st.session_state.index.as_query_engine(similarity_top_k=5)

        query_engine_tool = QueryEngineTool(
            query_engine=query_engine,
            metadata=ToolMetadata(
                name="health_document_retriever",
                description=("Access scientific health and nutrition information from our research database."),
            ),
        )
        
        st.session_state.agent_tools = [query_engine_tool]
        
        # Optimized system prompt
        st.session_state.base_system_prompt = f"""
        You are 'Aura', an expert AI health consultant. Respond in the user's language.

        **Key Principles:**
        - Be concise yet thorough
        - Use professional but accessible language
        - Cite research when available
        - Acknowledge limitations honestly
        - Structure complex information clearly

        **Response Format:**
        1. Direct answer to the question
        2. Supporting evidence/research
        3. Practical recommendations
        4. Key takeaways

        Use phrases like "Research indicates..." or "Studies show..." when referencing data.
        """

    except Exception as e:
        st.error(f"❌ Error initializing agent: {e}")
        st.session_state.agent_tools = []
        st.session_state.base_system_prompt = "You are a helpful health consultant."

# --- Optimized Streaming Response ---
def optimized_stream_response(text, speed=0.015):  # Slightly faster
    """Optimized streaming with better UX"""
    placeholder = st.empty()
    displayed_text = ""
    
    # Split into chunks for smoother streaming
    words = text.split(' ')
    for i, word in enumerate(words):
        displayed_text += word + ' '
        
        # Update less frequently for long texts
        if i % 3 == 0 or i == len(words) - 1:
            placeholder.markdown(displayed_text)
            time.sleep(speed)
    
    return displayed_text

# --- Modern Chat Interface ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history with modern styling
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "id" in message:
            col1, col2, col3 = st.columns([1, 1, 8])
            with col1:
                st.button("👍", key=f"good_{message['id']}", 
                         on_click=save_feedback, 
                         args=(message.get("question", ""), message["content"], True, selected_language))
            with col2:
                st.button("👎", key=f"bad_{message['id']}", 
                         on_click=save_feedback, 
                         args=(message.get("question", ""), message["content"], False, selected_language))

# Modern Chat Input
if prompt := st.chat_input(get_text("placeholder")):
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.status(get_text("thinking"), expanded=True) as status:
        try:
            # Optimized context building
            good_examples = get_good_examples(language_filter=selected_language)
            dynamic_prompt = st.session_state.base_system_prompt + good_examples
            dynamic_prompt += f"\n\nRespond in {SUPPORTED_LANGUAGES.get(selected_language, 'English')}."
            
            # Initialize or update agent
            if "agent" in st.session_state:
                try:
                    st.session_state.agent.system_prompt = dynamic_prompt
                    agent = st.session_state.agent
                except AttributeError:
                    agent = OpenAIAgent.from_tools(
                        tools=st.session_state.agent_tools,
                        llm=OpenAI(model="gpt-4", temperature=0.1),
                        verbose=False,  # Disable verbose for speed
                        system_prompt=dynamic_prompt
                    )
                    st.session_state.agent = agent
            else:
                agent = OpenAIAgent.from_tools(
                    tools=st.session_state.agent_tools,
                    llm=OpenAI(model="gpt-4", temperature=0.1),
                    verbose=False,
                    system_prompt=dynamic_prompt
                )
                st.session_state.agent = agent

            # Get response with timing
            start_time = time.time()
            response = agent.chat(prompt)
            response_time = time.time() - start_time
            
            message_id = os.urandom(6).hex()  # Shorter ID
            
            with st.chat_message("assistant"):
                # Use optimized streaming
                final_response = optimized_stream_response(response.response)
                
                # Modern feedback buttons
                col1, col2, col3, col4 = st.columns([1, 1, 2, 6])
                with col1:
                    st.button("👍", key=f"good_{message_id}", 
                             on_click=save_feedback, 
                             args=(prompt, response.response, True, selected_language))
                with col2:
                    st.button("👎", key=f"bad_{message_id}", 
                             on_click=save_feedback, 
                             args=(prompt, response.response, False, selected_language))
                with col3:
                    st.markdown(f'<div style="color: #666; font-size: 0.8em;">⏱️ {response_time:.1f}s</div>', unsafe_allow_html=True)

            st.session_state.messages.append({
                "role": "assistant", 
                "content": response.response, 
                "id": message_id,
                "question": prompt,
                "response_time": response_time,
                "language": selected_language
            })
            
            status.update(label=get_text("received"), state="complete")
            
        except Exception as e:
            status.update(label="❌ Error generating response", state="error")
            error_message = f"**I apologize, but I encountered a technical issue.**\n\nPlease try rephrasing your question or try again in a moment."
            st.error(f"Technical details: {str(e)}")
            
            message_id = os.urandom(6).hex()
            st.session_state.messages.append({
                "role": "assistant", 
                "content": error_message, 
                "id": message_id,
                "question": prompt,
                "error": True
            })

# --- Modern Performance Dashboard ---
with st.sidebar:
    if st.session_state.messages:
        st.markdown('<div class="glass-effect" style="padding: 1rem;">', unsafe_allow_html=True)
        st.header("📊 Session Analytics")
        total_messages = len(st.session_state.messages)
        assistant_messages = [msg for msg in st.session_state.messages if msg['role'] == 'assistant' and not msg.get('error')]
        
        if assistant_messages:
            avg_response_time = sum(msg.get('response_time', 0) for msg in assistant_messages) / len(assistant_messages)
            performance_rating = "⚡ Excellent" if avg_response_time < 3 else "✅ Good" if avg_response_time < 6 else "⚠️ Slow"
        else:
            avg_response_time = 0
            performance_rating = "No data"
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Messages", total_messages)
        with col2:
            st.metric("Avg Response", f"{avg_response_time:.1f}s")
        
        st.metric("Performance", performance_rating)
        st.markdown('</div>', unsafe_allow_html=True)

# Add quick action buttons
st.markdown("""
<div style='text-align: center; margin: 2rem 0;'>
    <h4>💡 Quick Questions</h4>
    <p>Try asking about:</p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
with col1:
    if st.button("🌿 Nutrition Tips", use_container_width=True):
        st.session_state.messages.append({"role": "user", "content": "What are the key nutritional benefits?"})
with col2:
    if st.button("💊 Supplement Guide", use_container_width=True):
        st.session_state.messages.append({"role": "user", "content": "Tell me about important supplements"})
with col3:
    if st.button("🏃 Wellness Advice", use_container_width=True):
        st.session_state.messages.append({"role": "user", "content": "Share some wellness best practices"})
with col4:
    if st.button("🔬 Research Insights", use_container_width=True):
        st.session_state.messages.append({"role": "user", "content": "What does recent research show?"})
