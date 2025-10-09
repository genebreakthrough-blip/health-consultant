import os
import pickle
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_parse import LlamaParse

# --- IMPORTANT: CONFIGURE YOUR API KEYS HERE ---
# It's recommended to use environment variables for security
# For example: os.environ["OPENAI_API_KEY"] = "YOUR_OPENAI_KEY"
os.environ["OPENAI_API_KEY"] = st.secrets.get("OPENAI_API_KEY")
os.environ["LLAMA_CLOUD_API_KEY"] = st.secrets.get("LLAMA_CLOUD_API_KEY")"


# --- 1. Define the directory for the saved index ---
PERSIST_DIR = "./storage"
# Create the directory if it doesn't exist
if not os.path.exists(PERSIST_DIR):
    os.makedirs(PERSIST_DIR)

# --- 2. Data Loading and Parsing ---
print("Starting to load and parse documents...")
# Configure LlamaParse for PDF files
parser = LlamaParse(
    result_type="markdown",
    verbose=True
)

# Use the parser in the SimpleDirectoryReader
# This will read all files from the 'data' folder
documents = SimpleDirectoryReader("data", file_extractor={".pdf": parser}).load_data()
print(f"Successfully loaded and parsed {len(documents)} document(s).")


# --- 3. Indexing the Documents ---
print("Creating the index from documents. This may take a few minutes...")
# Create the index from the parsed documents
index = VectorStoreIndex.from_documents(documents)
print("Index created successfully.")

# --- 4. Saving the Index and Documents to Disk ---
print(f"Saving the index to directory: {PERSIST_DIR}")
index.storage_context.persist(persist_dir=PERSIST_DIR)

# --- NEW: Save the processed documents object for the debug view ---
print("Saving the processed documents for debug view...")
with open(os.path.join(PERSIST_DIR, 'documents.pkl'), 'wb') as f:
    pickle.dump(documents, f)

print("---")
print("Preprocessing complete! The index and documents are saved.")
print("---")

