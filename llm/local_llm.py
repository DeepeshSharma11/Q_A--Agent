import os
from typing import List, Optional, Dict, Any
import json

class LocalLLM:
    """Wrapper for local LLM inference"""
    
    def __init__(self, model_path: str = None, model_name: str = "llama2", 
                 context_size: int = 2048, temperature: float = 0.7):
        """
        Initialize local LLM with different backends
        
        Args:
            model_path: Path to local model file (for llama.cpp)
            model_name: Name of model for HuggingFace/Transformers
            context_size: Maximum context length
            temperature: Sampling temperature
        """
        self.model_path = model_path
        self.model_name = model_name
        self.context_size = context_size
        self.temperature = temperature
        self.model = None
        self.tokenizer = None
        self.backend = self._detect_backend()
        
        # Initialize based on backend
        if self.backend == "llama_cpp":
            self._init_llama_cpp()
        elif self.backend == "transformers":
            self._init_transformers()
        elif self.backend == "mock":
            self._init_mock()
    
    def _detect_backend(self) -> str:
        """Detect which backend to use"""
        try:
            # Try to import llama-cpp-python
            import llama_cpp
            if self.model_path and os.path.exists(self.model_path):
                return "llama_cpp"
        except ImportError:
            pass
        
        try:
            # Try to import transformers
            import transformers
            return "transformers"
        except ImportError:
            pass
        
        # Fallback to mock backend
        return "mock"
    
    def _init_llama_cpp(self):
        """Initialize llama.cpp backend"""
        try:
            from llama_cpp import Llama
            self.model = Llama(
                model_path=self.model_path,
                n_ctx=self.context_size,
                n_threads=4,
                temperature=self.temperature
            )
            print(f"✅ Loaded llama.cpp model from {self.model_path}")
        except Exception as e:
            print(f"❌ Failed to load llama.cpp model: {e}")
            self._init_mock()
    
    def _init_transformers(self):
        """Initialize HuggingFace Transformers backend"""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
            
            model_name = self.model_name or "microsoft/phi-2"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
            print(f"✅ Loaded transformers model: {model_name}")
        except Exception as e:
            print(f"❌ Failed to load transformers model: {e}")
            self._init_mock()
    
    def _init_mock(self):
        """Initialize mock LLM for development/testing"""
        self.backend = "mock"
        print("⚠️ Using mock LLM backend for development")
    
    def generate(self, prompt: str, max_tokens: int = 500, **kwargs) -> str:
        """Generate text from prompt"""
        if self.backend == "llama_cpp" and self.model:
            return self._generate_llama_cpp(prompt, max_tokens, **kwargs)
        elif self.backend == "transformers" and self.model:
            return self._generate_transformers(prompt, max_tokens, **kwargs)
        else:
            return self._generate_mock(prompt, max_tokens, **kwargs)
    
    def _generate_llama_cpp(self, prompt: str, max_tokens: int, **kwargs) -> str:
        """Generate using llama.cpp"""
        try:
            response = self.model(
                prompt,
                max_tokens=max_tokens,
                temperature=kwargs.get('temperature', self.temperature),
                top_p=kwargs.get('top_p', 0.95),
                echo=False
            )
            return response['choices'][0]['text'].strip()
        except Exception as e:
            print(f"❌ Generation error: {e}")
            return f"Error generating response: {str(e)}"
    
    def _generate_transformers(self, prompt: str, max_tokens: int, **kwargs) -> str:
        """Generate using transformers"""
        try:
            import torch
            inputs = self.tokenizer(prompt, return_tensors="pt")
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=kwargs.get('temperature', self.temperature),
                    do_sample=True,
                    top_p=kwargs.get('top_p', 0.95),
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Remove the input prompt from the response
            response = response[len(prompt):].strip()
            return response
        except Exception as e:
            print(f"❌ Generation error: {e}")
            return f"Error generating response: {str(e)}"
    
    def _generate_mock(self, prompt: str, max_tokens: int, **kwargs) -> str:
        """Generate mock responses for testing"""
        # Simple mock responses based on keywords in prompt
        prompt_lower = prompt.lower()
        
        if "query analysis" in prompt_lower or "analyze" in prompt_lower:
            return """
            Analysis:
            - Main Topic: Information retrieval
            - Key Entities: Documents, queries, relevance
            - Query Type: Factual
            - Required Context: Technical documentation
            """
        elif "answer" in prompt_lower or "generate" in prompt_lower:
            return """
            Based on the provided context, here is the answer:
            
            The RAG system retrieves relevant documents using vector embeddings 
            and generates responses using large language models. This approach 
            combines the benefits of retrieval-based and generation-based methods.
            
            Citations: [1] [2]
            """
        elif "reflect" in prompt_lower or "review" in prompt_lower:
            return """
            Reflection:
            1. Missing Information: Specific implementation details
            2. Potential Inaccuracies: None identified
            3. Improvements: Add code examples
            """
        else:
            return "This is a mock response from the local LLM. Please configure a real model backend for production use."
    
    def generate_batch(self, prompts: List[str], **kwargs) -> List[str]:
        """Generate responses for multiple prompts"""
        return [self.generate(prompt, **kwargs) for prompt in prompts]
    
    def get_embedding(self, text: str) -> List[float]:
        """Get embeddings for text (mock implementation)"""
        # This should be moved to embedding_model.py
        # Simple mock embedding (random vector)
        import numpy as np
        np.random.seed(hash(text) % 2**32)
        return np.random.randn(384).tolist()