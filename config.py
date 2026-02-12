import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Vector Store
    VECTOR_STORE_PATH = "./data/vector_store"
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    
    # LLM Settings - Use a smaller model that's easier to download
    # LOCAL_LLM_PATH = "./models/llama-2-7b-chat.gguf"  # Comment this out for now
    LLM_MODEL_NAME = "microsoft/phi-2"  # Small, efficient model (~1.5GB)
    # Alternative: "TinyLlama/TinyLlama-1.1B-Chat-v1.0" (even smaller, ~700MB)
    LLM_CONTEXT_SIZE = 2048
    LLM_TEMPERATURE = 0.7
    
    # Agent Settings
    MAX_ITERATIONS = 3
    CONFIDENCE_THRESHOLD = 0.8
    
    # App Settings
    DEBUG = True
    HOST = "0.0.0.0"
    PORT = 5000