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
import time
from datetime import datetime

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
        # Check if secrets are available
        if "FIREBASE_SERVICE_ACCOUNT" not in st.secrets:
            st.warning("Firebase credentials not found in secrets. Feedback features will be disabled.")
            return None
            
        service_account_str = st.secrets["FIREBASE_SERVICE_ACCOUNT"]
        
        # Handle both string and dict formats
        if isinstance(service_account_str, str):
            service_account_info = json.loads(service_account_str)
        else:
            service_account_info = service_account_str
            
        cred = credentials.Certificate(service_account_info)
        
        if not firebase_admin._apps:
            firebase_admin.initialize_app(cred)
        
        # Test connection
        db = firestore.client()
        # Try a simple operation to verify connection
        db.collection('test_connection').limit(1).get()
        
        st.success("Firestore connected successfully!")
        return db
        
    except json.JSONDecodeError as e:
        st.error(f"Invalid Firebase service account JSON: {e}")
        return None
    except Exception as e:
        st.warning(f"Firestore initialization failed: {e}. Feedback features will be disabled.")
        return None

db = initialize_firestore()

def inject_css():
    """Inject CSS styles directly"""
    st.markdown("""
    <style>
    /* Smooth transitions */
    .stChatMessage {
        transition: all 0.3s ease;
    }

    /* Better mobile responsiveness */
    @media (max-width: 768px) {
        .stChatInput {
            position: fixed;
            bottom: 0;
            left: 0;
            right: 0;
            background: white;
            padding: 1rem;
            border-top: 1px solid #e0e0e0;
        }
    }

    /* Loading animation */
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }

    .loading {
        animation: pulse 1.5s ease-in-out infinite;
    }

    /* Custom styling for better appearance */
    .main-header {
        color: #2E8B57;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .language-selector {
        margin-bottom: 1rem;
    }
    
    .response-time {
        font-size: 0.8em;
        color: #666;
        text-align: right;
    }
    
    .warning-banner {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize CSS
inject_css()

# --- Enhanced UI with Language Support ---
st.set_page_config(
    page_title="My Custom Health Consultant",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Language selection in sidebar
with st.sidebar:
    st.markdown('<div class="language-selector">', unsafe_allow_html=True)
    st.header("🌍 Language Settings")
    selected_language = st.selectbox(
        "Choose your language:",
        options=list(SUPPORTED_LANGUAGES.keys()),
        format_func=lambda x: SUPPORTED_LANGUAGES[x],
        index=0
    )
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.header("Admin Controls")
    password = st.text_input("Enter Admin Password", type="password")
    admin_password = st.secrets.get("ADMIN_PASSWORD", "")

    if password == admin_password and admin_password:
        st.success("Admin access granted!")
        with st.expander("🔍 View Processed Documents"):
            if 'documents' in st.session_state and st.session_state.documents:
                for doc in st.session_state.documents:
                    filename = doc.metadata.get('file_name', 'Unnamed Document')
                    st.subheader(f"📄 {filename}")
                    st.text_area(f"doc_content_{filename}", value=doc.get_content(), height=200, disabled=True)
            else:
                st.write("No documents have been processed yet.")

# Show Firestore status
if db is None:
    st.markdown("""
    <div class="warning-banner">
    ⚠️ <strong>Note:</strong> Feedback system is currently disabled. Your likes/dislikes won't be saved.
    </div>
    """, unsafe_allow_html=True)

# Multilingual titles and prompts
MULTILINGUAL_TEXT = {
    "en": {
        "title": "My Custom Health Consultant",
        "placeholder": "Ask a health-related question...",
        "thinking": "Thinking, analyzing, and remembering...",
        "received": "Response received",
        "thanks": "Thanks! I'll remember this for next time.",
        "admin_granted": "Admin access granted!",
        "no_docs": "No documents have been processed yet.",
        "loading": "Processing your documents..."
    },
    "es": {
        "title": "Mi Consultor de Salud Personalizado",
        "placeholder": "Haz una pregunta relacionada con la salud...",
        "thinking": "Pensando, analizando y recordando...",
        "received": "Respuesta recibida",
        "thanks": "¡Gracias! Lo recordaré para la próxima vez.",
        "admin_granted": "¡Acceso de administrador concedido!",
        "no_docs": "No se han procesado documentos aún.",
        "loading": "Procesando sus documentos..."
    },
    "fr": {
        "title": "Mon Conseiller en Santé Personnalisé",
        "placeholder": "Posez une question liée à la santé...",
        "thinking": "Réflexion, analyse et mémorisation...",
        "received": "Réponse reçue",
        "thanks": "Merci ! Je m'en souviendrai pour la prochaine fois.",
        "admin_granted": "Accès administrateur accordé !",
        "no_docs": "Aucun document n'a été traité pour le moment.",
        "loading": "Traitement de vos documents..."
    }
    # Add more languages as needed...
}

def get_text(key):
    """Get multilingual text based on selected language"""
    lang_data = MULTILINGUAL_TEXT.get(selected_language, MULTILINGUAL_TEXT["en"])
    return lang_data.get(key, MULTILINGUAL_TEXT["en"][key])

st.markdown(f'<h1 class="main-header">{get_text("title")}</h1>', unsafe_allow_html=True)

# --- Enhanced Data Loading with Progress ---
@st.cache_resource(show_spinner=False)
def load_and_index_data():
    if not os.environ.get("LLAMA_CLOUD_API_KEY") or not os.environ.get("OPENAI_API_KEY"):
        st.error("API keys are not configured.")
        st.stop()
    
    with st.spinner(get_text("loading")):
        try:
            parser = LlamaParse(result_type="markdown", verbose=True)
            documents = SimpleDirectoryReader("data", file_extractor={".pdf": parser}).load_data()
            index = VectorStoreIndex.from_documents(documents)
            return index, documents
        except Exception as e:
            st.error(f"Error loading documents: {e}")
            # Create empty index as fallback
            from llama_index.core import Document
            documents = [Document(text="No documents available.")]
            index = VectorStoreIndex.from_documents(documents)
            return index, documents

if 'index' not in st.session_state or 'documents' not in st.session_state:
    st.session_state.index, st.session_state.documents = load_and_index_data()

# --- Enhanced Firebase Functions with Error Handling ---
def save_feedback(question, answer, is_good, user_language='en'):
    """Save feedback to Firestore with error handling"""
    if db is None:
        return  # Firestore not available
    
    try:
        if is_good:
            feedback_ref = db.collection('user_feedback').document()
            feedback_ref.set({
                'question': question,
                'answer': answer,
                'language': user_language,
                'timestamp': firestore.SERVER_TIMESTAMP
            })
            st.toast(get_text("thanks"), icon="👍")
    except Exception as e:
        # Silently fail - don't disrupt user experience
        pass

def get_good_examples(limit=3, language_filter=None):
    """Get good examples from Firestore with robust error handling"""
    if db is None:
        return ""  # Return empty string if Firestore not available
    
    try:
        # Build query
        query = db.collection('user_feedback').order_by('timestamp', direction=firestore.Query.DESCENDING)
        
        # Apply language filter if specified
        if language_filter:
            query = query.where('language', '==', language_filter)
        
        # Execute query with timeout handling
        docs = query.limit(limit).stream()
        
        examples = ""
        count = 0
        for doc in docs:
            data = doc.to_dict()
            examples += f"\n\nExample of a good past interaction:\n"
            examples += f"User asked: {data.get('question', 'Unknown')}\n"
            examples += f"A good response was: {data.get('answer', 'Unknown')}\n"
            count += 1
        
        return examples
        
    except Exception as e:
        # Log the error but don't break the application
        print(f"Error fetching examples from Firestore: {e}")
        return ""  # Return empty string on error

# --- Enhanced Custom Hybrid Retriever ---
class EnhancedHybridRetriever(BaseRetriever):
    """Enhanced hybrid retriever with better scoring and deduplication"""
    def __init__(self, vector_retriever, keyword_retriever):
        self._vector_retriever = vector_retriever
        self._keyword_retriever = keyword_retriever
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        try:
            # Retrieve from both methods
            vector_nodes = self._vector_retriever.retrieve(query_bundle)
            keyword_nodes = self._keyword_retriever.retrieve(query_bundle)
            
            # Combine and deduplicate
            all_nodes = {}
            for node in vector_nodes:
                if node.node.node_id not in all_nodes:
                    all_nodes[node.node.node_id] = node
                    # Boost vector search scores slightly
                    node.score = node.score * 1.1 if node.score else 0.5
            
            for node in keyword_nodes:
                if node.node.node_id in all_nodes:
                    # If both retrievers found it, boost the score
                    all_nodes[node.node.node_id].score = (all_nodes[node.node.node_id].score or 0) + 0.2
                else:
                    all_nodes[node.node.node_id] = node
            
            # Sort by score and return
            sorted_nodes = sorted(all_nodes.values(), key=lambda x: x.score or 0, reverse=True)
            return sorted_nodes[:10]  # Return top 10
        except Exception as e:
            # Fallback to vector retriever only
            st.warning(f"Hybrid retrieval failed, using vector search only: {e}")
            return self._vector_retriever.retrieve(query_bundle)[:10]

# --- Initialize Enhanced Agent ---
if "agent" not in st.session_state:
    try:
        # Create enhanced retrievers
        vector_retriever = st.session_state.index.as_retriever(similarity_top_k=7)
        nodes = list(st.session_state.index.docstore.docs.values())
        
        if nodes and len(nodes) > 0:
            bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=7)
            enhanced_retriever = EnhancedHybridRetriever(vector_retriever, bm25_retriever)
            query_engine = RetrieverQueryEngine(retriever=enhanced_retriever)
        else:
            query_engine = st.session_state.index.as_query_engine(similarity_top_k=7)

        query_engine_tool = QueryEngineTool(
            query_engine=query_engine,
            metadata=ToolMetadata(
                name="chlorella_document_retriever",
                description=("Use this tool to search for specific scientific and nutritional information about Chlorella Sorokiniana..."),
            ),
        )
        
        st.session_state.agent_tools = [query_engine_tool]
        
        # Enhanced multilingual system prompt
        st.session_state.base_system_prompt = f"""
        You are 'Aura,' an expert AI health consultant. You are designed to be multilingual and responsive.

        **Language Response Rule:** Always respond in the same language as the user's question. If the user asks in multiple languages, respond in the dominant language of their query.

        **Your Core Task:** To answer user questions by rigorously analyzing our internal research data and presenting the findings in an authoritative and helpful manner.

        **Multilingual Capabilities:**
        - Detect the user's language automatically
        - Provide accurate, culturally appropriate responses
        - Maintain professional tone across all languages

        **Response Guidelines:**
        1. **Be Direct and Responsive:** Answer questions directly without unnecessary preamble
        2. **Use Professional Language:** Present information authoritatively using phrases like "Our research indicates..." or "The data shows..."
        3. **Handle Unknowns Gracefully:** If information is missing, say "Based on our current research database..."
        4. **Be Concise but Thorough:** Provide complete answers without unnecessary verbosity
        5. **Maintain Context:** Remember conversation history and reference previous points when relevant

        **Technical Instructions:**
        - Always format responses professionally with clear structure
        - Use bullet points or numbered lists for multiple items
        - Include key takeaways when appropriate
        - Be proactive in providing complete information

        Below are examples of helpful interactions. Use them as guidance:
        """
        
    except Exception as e:
        st.error(f"Error initializing agent: {e}")
        # Create a basic agent as fallback
        st.session_state.agent_tools = []
        st.session_state.base_system_prompt = "You are a helpful health consultant."

# --- Enhanced Chat History with Typing Effect ---
def stream_response(text, speed=0.02):
    """Simulate typing effect for better user experience"""
    placeholder = st.empty()
    displayed_text = ""
    try:
        for char in text:
            displayed_text += char
            placeholder.markdown(displayed_text)
            time.sleep(speed)
        return displayed_text
    except Exception:
        # Fallback: just display the text normally
        placeholder.markdown(text)
        return text

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "id" in message:
            col1, col2, _ = st.columns([1, 1, 5])
            with col1:
                st.button("👍", key=f"good_{message['id']}", 
                         on_click=save_feedback, 
                         args=(message.get("question", ""), message["content"], True, selected_language))
            with col2:
                st.button("👎", key=f"bad_{message['id']}", 
                         on_click=save_feedback, 
                         args=(message.get("question", ""), message["content"], False, selected_language))

# --- Enhanced User Input Handling ---
if prompt := st.chat_input(get_text("placeholder")):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.status(get_text("thinking"), expanded=True) as status:
        try:
            # Enhanced context with language-specific examples
            good_examples = get_good_examples(language_filter=selected_language)
            dynamic_prompt = st.session_state.base_system_prompt + good_examples
            
            # Add language context
            current_language_name = SUPPORTED_LANGUAGES.get(selected_language, "English")
            dynamic_prompt += f"\n\nCurrent user language: {current_language_name}. Respond in this language."
            
            # Initialize or update agent
            if "agent" in st.session_state:
                try:
                    st.session_state.agent.system_prompt = dynamic_prompt
                    agent = st.session_state.agent
                except AttributeError:
                    # Recreate agent if system_prompt attribute doesn't exist
                    agent = OpenAIAgent.from_tools(
                        tools=st.session_state.agent_tools,
                        llm=OpenAI(model="gpt-4", temperature=0.1),
                        verbose=True,
                        system_prompt=dynamic_prompt
                    )
                    st.session_state.agent = agent
            else:
                agent = OpenAIAgent.from_tools(
                    tools=st.session_state.agent_tools,
                    llm=OpenAI(model="gpt-4", temperature=0.1),
                    verbose=True,
                    system_prompt=dynamic_prompt
                )
                st.session_state.agent = agent

            # Get response
            start_time = time.time()
            response = agent.chat(prompt)
            response_time = time.time() - start_time
            
            message_id = os.urandom(8).hex()
            
            with st.chat_message("assistant"):
                # Use streaming for better UX
                final_response = stream_response(response.response, speed=0.01)
                
                col1, col2, col3 = st.columns([1, 1, 5])
                with col1:
                    st.button("👍", key=f"good_{message_id}", 
                             on_click=save_feedback, 
                             args=(prompt, response.response, True, selected_language))
                with col2:
                    st.button("👎", key=f"bad_{message_id}", 
                             on_click=save_feedback, 
                             args=(prompt, response.response, False, selected_language))
                with col3:
                    st.markdown(f'<div class="response-time">Response time: {response_time:.2f}s</div>', unsafe_allow_html=True)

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
            status.update(label="Error generating response", state="error")
            error_message = f"Sorry, I encountered an error: {str(e)}"
            st.error(error_message)
            
            # Add error message to chat
            message_id = os.urandom(8).hex()
            st.session_state.messages.append({
                "role": "assistant", 
                "content": error_message, 
                "id": message_id,
                "question": prompt,
                "error": True
            })

# --- Performance Monitoring ---
with st.sidebar:
    if st.session_state.messages:
        st.header("📊 Session Stats")
        total_messages = len(st.session_state.messages)
        assistant_messages = [msg for msg in st.session_state.messages if msg['role'] == 'assistant' and not msg.get('error')]
        if assistant_messages:
            avg_response_time = sum(msg.get('response_time', 0) for msg in assistant_messages) / len(assistant_messages)
        else:
            avg_response_time = 0
        
        st.metric("Total Messages", total_messages)
        st.metric("Avg Response Time", f"{avg_response_time:.2f}s" if avg_response_time > 0 else "N/A")
