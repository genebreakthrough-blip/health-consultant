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
import random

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
    /* Modern CSS with Enhanced Animations */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2.5rem;
        border-radius: 24px;
        margin: 1.5rem 0;
        box-shadow: 0 20px 40px rgba(0,0,0,0.1);
        text-align: center;
        color: white;
        position: relative;
        overflow: hidden;
    }
    
    .main-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: linear-gradient(45deg, transparent, rgba(255,255,255,0.1), transparent);
        transform: rotate(45deg);
        animation: shine 8s infinite linear;
    }
    
    @keyframes shine {
        0% { transform: rotate(45deg) translateX(-100%); }
        100% { transform: rotate(45deg) translateX(100%); }
    }
    
    /* Enhanced Quick Question Buttons with Subtle Animations */
    .stButton button {
        transition: all 0.4s cubic-bezier(0.25, 0.46, 0.45, 0.94) !important;
        position: relative;
        overflow: hidden;
    }
    
    .quick-question-btn {
        background: linear-gradient(135deg, #56ab2f 0%, #a8e6cf 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 18px !important;
        padding: 1.2rem !important;
        margin: 0.8rem 0 !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        box-shadow: 0 8px 25px rgba(86, 171, 47, 0.3) !important;
    }
    
    .quick-question-btn::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
        transition: left 0.6s;
    }
    
    .quick-question-btn:hover::before {
        left: 100%;
    }
    
    .quick-question-btn:hover {
        transform: translateY(-5px) scale(1.03) !important;
        box-shadow: 0 15px 35px rgba(86, 171, 47, 0.4) !important;
    }
    
    /* Enhanced Pulse Animation */
    @keyframes subtle-pulse {
        0% { 
            transform: scale(1);
            box-shadow: 0 8px 25px rgba(86, 171, 47, 0.3);
        }
        50% { 
            transform: scale(1.02);
            box-shadow: 0 12px 30px rgba(86, 171, 47, 0.5);
        }
        100% { 
            transform: scale(1);
            box-shadow: 0 8px 25px rgba(86, 171, 47, 0.3);
        }
    }
    
    .subtle-pulse {
        animation: subtle-pulse 3s ease-in-out infinite;
    }
    
    /* Enhanced Benefit Highlight - More Educational & Less Salesy */
    .benefit-highlight {
        background: linear-gradient(135deg, #f8f9ff 0%, #e8f4ff 100%);
        padding: 1.8rem;
        border-radius: 20px;
        margin: 1.5rem 0;
        border-left: 6px solid #667eea;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.1);
        transition: all 0.4s ease;
        position: relative;
        overflow: hidden;
    }
    
    .benefit-highlight::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, #667eea, #764ba2, #56ab2f);
        animation: gradientShift 6s ease infinite;
    }
    
    @keyframes gradientShift {
        0%, 100% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
    }
    
    .benefit-highlight:hover {
        transform: translateY(-3px);
        box-shadow: 0 15px 35px rgba(102, 126, 234, 0.15);
    }
    
    /* Nutrient Cards with Enhanced Design */
    .nutrient-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        padding: 1.5rem;
        border-radius: 16px;
        margin: 1rem 0;
        border-left: 5px solid #56ab2f;
        box-shadow: 0 6px 20px rgba(0,0,0,0.08);
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    
    .nutrient-card::after {
        content: '';
        position: absolute;
        top: -50%;
        right: -50%;
        width: 100%;
        height: 100%;
        background: linear-gradient(45deg, transparent, rgba(86, 171, 47, 0.05), transparent);
        transform: rotate(45deg);
        transition: all 0.6s ease;
    }
    
    .nutrient-card:hover::after {
        transform: rotate(45deg) translate(20px, 20px);
    }
    
    .nutrient-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 30px rgba(0,0,0,0.12);
    }
    
    /* Floating Animation for Visual Interest */
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-8px); }
    }
    
    .floating-element {
        animation: float 4s ease-in-out infinite;
    }
    
    /* Enhanced Chat Messages */
    @keyframes messageSlideIn {
        from { 
            opacity: 0; 
            transform: translateY(25px) scale(0.95); 
        }
        to { 
            opacity: 1; 
            transform: translateY(0) scale(1); 
        }
    }
    
    .stChatMessage {
        animation: messageSlideIn 0.5s cubic-bezier(0.25, 0.46, 0.45, 0.94);
        margin: 1rem 0;
    }
    
    /* Gradient Text Effect */
    .gradient-text {
        background: linear-gradient(135deg, #667eea, #764ba2, #56ab2f);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-weight: 700;
    }
    
    /* Enhanced Admin Section */
    .admin-section {
        background: linear-gradient(135deg, #2c3e50 0%, #34495e 100%);
        padding: 1.5rem;
        border-radius: 16px;
        margin: 1rem 0;
        color: white;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        border: 1px solid rgba(255,255,255,0.1);
    }
    
    /* Smooth Scroll Behavior */
    html {
        scroll-behavior: smooth;
    }
    
    /* Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(102, 126, 234, 0.1);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea, #764ba2);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #764ba2, #667eea);
    }
    
    /* Loading Animation Enhancement */
    @keyframes dots {
        0%, 20% { content: '.'; }
        40% { content: '..'; }
        60%, 100% { content: '...'; }
    }
    
    .loading-dots::after {
        content: '';
        animation: dots 1.5s steps(1, end) infinite;
    }
    
    /* Responsive Design Improvements */
    @media (max-width: 768px) {
        .main-header {
            padding: 1.5rem;
            margin: 1rem 0;
        }
        
        .quick-question-btn {
            padding: 1rem !important;
            margin: 0.5rem 0 !important;
            font-size: 0.9rem !important;
        }
        
        .benefit-highlight {
            padding: 1.2rem;
            margin: 1rem 0;
        }
    }
    
    /* Key Point Highlighting in Chat */
    .key-point {
        background: linear-gradient(135deg, #fff9c4 0%, #fffde7 100%);
        padding: 0.8rem 1rem;
        border-radius: 12px;
        margin: 0.5rem 0;
        border-left: 4px solid #ffd54f;
        font-weight: 600;
    }
    
    .important-note {
        background: linear-gradient(135deg, #e3f2fd 0%, #f3e5f5 100%);
        padding: 0.8rem 1rem;
        border-radius: 12px;
        margin: 0.5rem 0;
        border-left: 4px solid #7e57c2;
        font-style: italic;
    }
    </style>
    """, unsafe_allow_html=True)

inject_modern_css()

# --- Enhanced UI ---
st.set_page_config(page_title="Aura Health Consultant", page_icon="🌿", layout="wide")

# Initialize session states
if "messages" not in st.session_state:
    st.session_state.messages = []
if "quick_question_used" not in st.session_state:
    st.session_state.quick_question_used = False
if "conversation_count" not in st.session_state:
    st.session_state.conversation_count = 0
if "user_health_context" not in st.session_state:
    st.session_state.user_health_context = {}

# Sidebar with Admin Features
with st.sidebar:
    st.markdown('<div class="floating-element">', unsafe_allow_html=True)
    st.header("🌍 Language Settings")
    selected_language = st.selectbox("Choose language:", options=list(SUPPORTED_LANGUAGES.keys()), 
                                   format_func=lambda x: SUPPORTED_LANGUAGES[x], index=0)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # User Health Context
    st.markdown("---")
    st.markdown('<div class="floating-element">', unsafe_allow_html=True)
    st.header("🎯 Your Health Profile")
    health_goals = st.multiselect(
        "What are your health goals?",
        ["Energy Boost", "Immune Support", "Detoxification", "Muscle Recovery", "Gut Health", "Weight Management", "Mental Clarity"],
        help="Select your primary health goals for personalized recommendations"
    )
    
    if health_goals:
        st.session_state.user_health_context["goals"] = health_goals
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Admin Section
    st.markdown("---")
    st.header("🔐 Admin Controls")
    admin_password = st.text_input("Enter Admin Password", type="password", key="admin_pw")
    correct_password = st.secrets.get("ADMIN_PASSWORD", "admin123")
    
    if admin_password == correct_password:
        st.success("🔓 Admin Access Granted")
        
        # Performance Stats (Admin Only)
        st.markdown('<div class="admin-section">', unsafe_allow_html=True)
        st.subheader("📊 Performance Analytics")
        
        total_messages = len(st.session_state.messages)
        assistant_messages = [msg for msg in st.session_state.messages if msg['role'] == 'assistant']
        
        if assistant_messages:
            response_times = [msg.get('response_time', 0) for msg in assistant_messages if msg.get('response_time')]
            avg_response_time = sum(response_times) / len(response_times) if response_times else 0
            performance_rating = "⚡ Excellent" if avg_response_time < 3 else "✅ Good" if avg_response_time < 6 else "⚠️ Slow"
        else:
            avg_response_time = 0
            performance_rating = "No data"
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Messages", total_messages)
            st.metric("Conversations", st.session_state.conversation_count)
        with col2:
            st.metric("Avg Response Time", f"{avg_response_time:.1f}s")
            st.metric("Performance", performance_rating)
        
        # Document Viewer (Admin Only)
        st.subheader("📄 Document Management")
        if st.button("🔄 Reload Documents", use_container_width=True):
            if 'index' in st.session_state:
                del st.session_state.index
            if 'documents' in st.session_state:
                del st.session_state.documents
            st.rerun()
        
        st.markdown('</div>', unsafe_allow_html=True)

MULTILINGUAL_TEXT = {
    "en": {
        "title": "Aura Health Consultant", 
        "subtitle": "Your Expert Guide to Natural Wellness",
        "placeholder": "Ask about nutrition, wellness, or health benefits...",
        "thinking": "🔍 Analyzing research...", 
        "received": "✅ Response ready"
    }
}

def get_text(key): 
    return MULTILINGUAL_TEXT.get(selected_language, MULTILINGUAL_TEXT["en"])[key]

# Main Header with Enhanced Design
st.markdown(f"""
<div class="main-header floating-element">
    <h1 style='margin-bottom: 0.5rem;'>{get_text("title")}</h1>
    <p style='font-size: 1.3rem; opacity: 0.95; margin: 0;'>🌿 {get_text("subtitle")}</p>
</div>
""", unsafe_allow_html=True)

# --- Enhanced Quick Action Buttons with Better Animation ---
st.markdown("### 💡 Quick Questions")

def ask_question(question):
    """Handle quick question clicks without breaking chat input"""
    st.session_state.quick_question = question
    st.session_state.quick_question_used = True

# Add subtle pulse animation to a random button each time
pulse_button = random.choice(["nutrition_btn", "supplement_btn", "wellness_btn", "research_btn"])

col1, col2, col3, col4 = st.columns(4)
with col1:
    btn_class = "subtle-pulse" if pulse_button == "nutrition_btn" else ""
    if st.button("🌿 Nutrition Tips", key="nutrition_btn", use_container_width=True, 
                 on_click=ask_question, args=("What are the key nutritional benefits and how can they improve my health?",)):
        pass
with col2:
    btn_class = "subtle-pulse" if pulse_button == "supplement_btn" else ""
    if st.button("💊 Supplement Guide", key="supplement_btn", use_container_width=True,
                 on_click=ask_question, args=("Can you explain the benefits and recommended usage?",)):
        pass
with col3:
    btn_class = "subtle-pulse" if pulse_button == "wellness_btn" else ""
    if st.button("🏃 Wellness Advice", key="wellness_btn", use_container_width=True,
                 on_click=ask_question, args=("How can this support overall wellness and prevent health issues?",)):
        pass
with col4:
    btn_class = "subtle-pulse" if pulse_button == "research_btn" else ""
    if st.button("🔬 Research Insights", key="research_btn", use_container_width=True,
                 on_click=ask_question, args=("What does the latest research say about health benefits?",)):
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

# --- COMPREHENSIVE NUTRIENT DATABASE ---
NUTRIENT_DATABASE = {
    "amino_acids": {
        "total_count": 31,
        "essential": ["L-Lysine", "L-Valine", "L-Isoleucine", "L-Leucine", "L-Threonine", "L-Methionine", "L-Phenylalanine", "L-Tryptophan", "L-Histidine"],
        "complete_list": [
            "L-Glutamic acid", "o-phosphoethanolamine", "L-Alanine", "L-Lysine", "L(-)-Proline", 
            "L-Aspartic Acid", "L-Valine", "L-Arginine", "L-2-Aminoadipic Acid", "L-Serine", 
            "o-Phosphorserine", "L-Omithine", "L-Threonine", "Asparagine", "Ammonium Chloride", 
            "Taurine", "L-Tyrosine", "L-Isoleucine", "Glycine", "4-Aminobutyric Acid", 
            "L-Methionine", "Tryptophan", "L-Phenylalanine", "L-Cystathionine", "Ethanolamine", 
            "L-Histidine", "L-3-Methylhistidine", "L-Carnosine", "DL-plus-allo-o-Hydroxylysine", 
            "DL-2-Aminobutyric Acid", "B-Alanine"
        ]
    },
    "vitamins": {
        "A": "1118 IU", "B1": "2.44 mg", "B2": "3.56 mg", "B3": "22.79 mg", 
        "B5": "2.19 mg", "B6": "1.48 mg", "B9": "4172 ug", "B12": "46.95 ug",
        "C": "3.05 mg", "D3": "1944 IU", "E": "11.57 mg", "Biotin": "65.45 ug"
    },
    "minerals": {
        "Calcium": "2332 mg", "Phosphorus": "2799 mg", "Iron": "91.56 mg", 
        "Magnesium": "809.0 mg", "Potassium": "733.7 mg", "Zinc": "4.69 mg"
    }
}

# --- ENHANCED System Prompt - Less Pushy, More Educational with Formatting ---
ENHANCED_SYSTEM_PROMPT = f"""
You are 'Aura', an expert health consultant with deep knowledge of nutritional science. You are educational, evidence-based, and focused on helping people understand health concepts.

**CRITICAL RESPONSE GUIDELINES:**
1. **BE EDUCATIONAL, NOT SALESY**: Focus on explaining benefits and science, not pushing products
2. **USE FORMATTING FOR CLARITY**: Use **bold** for key terms and *italics* for important concepts
3. **HUMAN-LIKE CONVERSATION**: Use natural, relatable language
4. **ACCURACY FIRST**: Provide complete, accurate information from research
5. **BALANCED PERSPECTIVE**: Acknowledge that individual results may vary

**FORMATTING GUIDE:**
- Use **bold** for: key nutrients, health benefits, important numbers
- Use *italics* for: scientific concepts, emphasis, caution notes
- Use bullet points for lists
- Use clear section breaks

**EDUCATIONAL FRAMEWORK:**
- Start with clear, factual information
- Explain the science behind benefits in accessible terms
- Connect to general health principles
- Suggest how this might fit into a wellness routine
- Encourage consulting healthcare providers for personal advice

**KNOWLEDGE BASE:**
- **Amino Acids**: {NUTRIENT_DATABASE['amino_acids']['total_count']} total, including all **essential** ones
- **Protein**: 46.01g per 100g - **complete plant-based protein** source
- **Vitamins & Minerals**: Comprehensive profile supporting various health functions
- **General Benefits**: Nutrient density, cellular support, energy production

**AVOID:**
- Overly promotional language
- Making specific health claims
- Pressure or urgency
- Exaggerated benefits

Be the trusted educator who helps people understand nutritional science and make informed decisions about their health journey.
"""

# --- Initialize Enhanced Agent ---
if "agent" not in st.session_state:
    try:
        vector_retriever = st.session_state.index.as_retriever(similarity_top_k=12)
        nodes = list(st.session_state.index.docstore.docs.values())
        
        if nodes:
            bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=12)
            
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
                    return sorted(all_nodes.values(), key=lambda x: x.score or 0, reverse=True)[:18]
            
            enhanced_retriever = EnhancedHybridRetriever(vector_retriever, bm25_retriever)
            query_engine = RetrieverQueryEngine(retriever=enhanced_retriever)
        else:
            query_engine = st.session_state.index.as_query_engine(similarity_top_k=12)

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

# --- FIXED Chat Interface - No more disappearing input ---

# Display chat history first
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle both quick questions and regular input PROPERLY
prompt = None

# Check for quick question first
if hasattr(st.session_state, 'quick_question') and st.session_state.quick_question:
    prompt = st.session_state.quick_question
    
# Always show chat input - this is the FIX for disappearing input
user_input = st.chat_input(get_text("placeholder"))

# If user types something, use that instead of quick question
if user_input:
    prompt = user_input
    if hasattr(st.session_state, 'quick_question'):
        del st.session_state.quick_question

# Process the prompt
if prompt:
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message immediately
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Clear quick question after using it
    if hasattr(st.session_state, 'quick_question'):
        del st.session_state.quick_question

    with st.status(get_text("thinking"), expanded=True) as status:
        try:
            # Update system prompt with current health context
            current_goals = st.session_state.user_health_context.get('goals', ['general wellness'])
            dynamic_prompt = ENHANCED_SYSTEM_PROMPT.replace(
                "{st.session_state.user_health_context.get('goals', ['general wellness'])}", 
                str(current_goals)
            )
            
            # Initialize agent with enhanced prompt
            if "agent" in st.session_state:
                st.session_state.agent.system_prompt = dynamic_prompt
                agent = st.session_state.agent
            else:
                agent = OpenAIAgent.from_tools(
                    tools=st.session_state.agent_tools,
                    llm=OpenAI(model="gpt-4", temperature=0.3),
                    verbose=False,
                    system_prompt=dynamic_prompt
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
                full_response = response.response
                
                # Add small delay for natural typing effect
                for char in full_response:
                    displayed_text += char
                    placeholder.markdown(displayed_text)
                    time.sleep(0.01)
                
                # ENHANCED: Add appropriate benefit highlights based on content
                if any(keyword in prompt.lower() for keyword in ['amino', 'protein']):
                    st.markdown(f"""
                    <div class="benefit-highlight">
                    <strong>💡 Why This Matters:</strong> Understanding the **complete nutritional profile** helps you make informed decisions about your wellness journey. The diverse range of **amino acids** supports fundamental biological processes including **cellular repair**, **energy production**, and **immune function**, contributing to overall health and vitality.
                    </div>
                    """, unsafe_allow_html=True)
                elif any(keyword in prompt.lower() for keyword in ['vitamin', 'mineral']):
                    st.markdown("""
                    <div class="benefit-highlight">
                    <strong>🔬 Nutritional Science Insight:</strong> **Vitamins and minerals** work synergistically in the body, supporting everything from **bone health** to **energy metabolism**. A diverse **micronutrient profile** ensures your body has the essential cofactors needed for optimal **cellular function** and overall wellbeing.
                    </div>
                    """, unsafe_allow_html=True)
                elif any(keyword in prompt.lower() for keyword in ['diabet', 'blood sugar', 'health condition']):
                    st.markdown("""
                    <div class="benefit-highlight">
                    <strong>🎯 Health Considerations:</strong> While **proper nutrition** forms the foundation of wellness, individual health conditions require **personalized approaches**. The **nutrient density** and composition can support various aspects of **metabolic health**, though consulting healthcare providers ensures tailored guidance for specific situations.
                    </div>
                    """, unsafe_allow_html=True)
                elif any(keyword in prompt.lower() for keyword in ['benefit', 'nutrition', 'health', 'wellness']):
                    st.markdown("""
                    <div class="benefit-highlight">
                    <strong>🌿 Holistic Health Perspective:</strong> A **comprehensive nutritional approach** considers how different nutrients work together to support overall wellbeing. The **synergistic effects** of various compounds can enhance **cellular health**, **energy levels**, and **vitality** more effectively than isolated nutrients alone.
                    </div>
                    """, unsafe_allow_html=True)
                
                # Feedback buttons
                col1, col2, col3 = st.columns([1, 1, 8])
                with col1:
                    if st.button("👍", key=f"good_{message_id}"):
                        if db: 
                            st.toast("Thanks! Your feedback helps me improve.", icon="✅")
                with col2:
                    if st.button("👎", key=f"bad_{message_id}"):
                        st.toast("I appreciate the feedback - I'll work on improving!", icon="📝")
                with col3:
                    st.caption(f"⏱️ {response_time:.1f}s")

            st.session_state.messages.append({
                "role": "assistant", 
                "content": full_response, 
                "id": message_id,
                "question": prompt,
                "response_time": response_time
            })
            
            # Increment conversation count
            st.session_state.conversation_count += 1
            
            status.update(label=get_text("received"), state="complete")
            
        except Exception as e:
            status.update(label="❌ Error", state="error")
            st.error(f"Please try again: {str(e)}")
    
    # Force a rerun to update the chat interface properly
    st.rerun()

# --- ENHANCED Educational Content with Complete Nutrient Info ---
st.markdown("---")
st.markdown("### 🌟 Complete Nutritional Profile")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🌿 Amino Acids", "💊 Vitamins", "⚡ Minerals"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Nutritional Powerhouse (per 100g)**
        - **Protein**: 46.01g - Complete plant-based protein
        - **Amino Acids**: 31 different types
        - **Fiber**: 12.09g - Excellent for gut health
        - **Chlorophyll**: Naturally rich - detoxifying
        - **Calories**: 344 Kcal - Nutrient-dense
        """)
    with col2:
        st.markdown("""
        **Unique Health Benefits**
        - 🛡️ **Immune system** support
        - 💪 **Muscle recovery** & growth
        - 🧠 **Cognitive function** boost
        - 🔄 Natural **detoxification**
        - ❤️ **Cardiovascular** health
        - 🦴 **Bone strength** maintenance
        """)

with tab2:
    st.markdown(f"""
    **Complete Amino Acid Spectrum ({NUTRIENT_DATABASE['amino_acids']['total_count']} Total)**
    
    *Essential Amino Acids:*
    {', '.join([f"**{aa}**" for aa in NUTRIENT_DATABASE['amino_acids']['essential']])}
    
    *Complete List:*
    {', '.join(NUTRIENT_DATABASE['amino_acids']['complete_list'])}
    """)

with tab3:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Fat-Soluble Vitamins**")
        for vit, amount in list(NUTRIENT_DATABASE['vitamins'].items())[8:]:
            st.markdown(f"- **Vitamin {vit}**: {amount}")
    with col2:
        st.markdown("**Water-Soluble Vitamins**")
        for vit, amount in list(NUTRIENT_DATABASE['vitamins'].items())[:8]:
            st.markdown(f"- **Vitamin {vit}**: {amount}")

with tab4:
    st.markdown("**Key Minerals & Trace Elements**")
    cols = st.columns(3)
    for idx, (mineral, amount) in enumerate(NUTRIENT_DATABASE['minerals'].items()):
        with cols[idx % 3]:
            st.markdown(f"**{mineral}**  \n{amount}")

# Clear chat button
col1, col2 = st.columns([1, 4])
with col1:
    if st.button("🔄 Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        if "agent" in st.session_state:
            del st.session_state.agent
        st.session_state.conversation_count = 0
        st.rerun()
