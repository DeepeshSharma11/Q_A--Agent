import numpy as np
from typing import List, Union
import os

class EmbeddingModel:
    """Embedding model wrapper for text to vector conversion"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embedding model
        
        Args:
            model_name: Name of the sentence-transformers model
        """
        self.model_name = model_name
        self.model = None
        self.backend = self._detect_backend()
        
        if self.backend == "sentence_transformers":
            self._init_sentence_transformers()
        elif self.backend == "huggingface":
            self._init_huggingface()
        else:
            self._init_mock()
    
    def _detect_backend(self) -> str:
        """Detect which embedding backend to use"""
        try:
            import sentence_transformers
            return "sentence_transformers"
        except ImportError:
            try:
                from transformers import AutoModel, AutoTokenizer
                return "huggingface"
            except ImportError:
                return "mock"
    
    def _init_sentence_transformers(self):
        """Initialize sentence-transformers backend"""
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            print(f"✅ Loaded sentence-transformers model: {self.model_name}")
        except Exception as e:
            print(f"❌ Failed to load sentence-transformers model: {e}")
            self._init_mock()
    
    def _init_huggingface(self):
        """Initialize HuggingFace transformers backend"""
        try:
            from transformers import AutoModel, AutoTokenizer
            import torch
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            print(f"✅ Loaded HuggingFace model: {self.model_name}")
        except Exception as e:
            print(f"❌ Failed to load HuggingFace model: {e}")
            self._init_mock()
    
    def _init_mock(self):
        """Initialize mock embedding model for development"""
        self.backend = "mock"
        print("⚠️ Using mock embedding model for development")
    
    def embed(self, text: Union[str, List[str]]) -> List[float]:
        """
        Generate embedding for single text
        
        Args:
            text: Input text string
            
        Returns:
            Embedding vector as list of floats
        """
        if isinstance(text, list):
            return self.embed_batch(text)[0]
        
        if self.backend == "sentence_transformers" and self.model:
            return self.model.encode(text).tolist()
        elif self.backend == "huggingface" and self.model:
            return self._embed_huggingface(text)
        else:
            return self._embed_mock(text)
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts
        
        Args:
            texts: List of input texts
            
        Returns:
            List of embedding vectors
        """
        if self.backend == "sentence_transformers" and self.model:
            embeddings = self.model.encode(texts)
            return [emb.tolist() for emb in embeddings]
        elif self.backend == "huggingface" and self.model:
            return [self._embed_huggingface(text) for text in texts]
        else:
            return [self._embed_mock(text) for text in texts]
    
    def _embed_huggingface(self, text: str) -> List[float]:
        """Generate embedding using HuggingFace model"""
        try:
            import torch
            inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            # Use mean pooling
            embeddings = outputs.last_hidden_state.mean(dim=1)
            return embeddings[0].tolist()
        except Exception as e:
            print(f"❌ HuggingFace embedding error: {e}")
            return self._embed_mock(text)
    
    def _embed_mock(self, text: str) -> List[float]:
        """Generate mock embedding for development"""
        # Generate deterministic random embedding based on text hash
        np.random.seed(hash(text) % 2**32)
        return np.random.randn(384).tolist()
    
    @property
    def dimension(self) -> int:
        """Get embedding dimension"""
        if self.backend == "sentence_transformers" and self.model:
            return self.model.get_sentence_embedding_dimension()
        else:
            return 384  # Default for mock/all-MiniLM-L6-v2