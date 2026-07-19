import os
from dotenv import load_dotenv

load_dotenv()

# --- LLM ---
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL: str = "llama-3.1-8b-instant"  # Fast, free-tier Groq model (llama3-8b-8192 decommissioned)

# --- Retrieval ---
TOP_K: int = int(os.getenv("TOP_K", "4"))          # Number of chunks to retrieve per query
RETRY_LIMIT: int = int(os.getenv("RETRY_LIMIT", "2"))  # Max rewrite+re-retrieve attempts

# --- Chunking ---
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "64"))

# --- ChromaDB ---
CHROMA_PATH: str = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "docs")

# --- Embedding ---
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"  # Local sentence-transformers model
