from typing import List, Dict, Optional
from rag.embedding_model import EmbeddingModel
from rag.vector_store import VectorStore

class RAGEngine:
    """RAG (Retrieval-Augmented Generation) Engine"""
    
    def __init__(self, embedding_model: EmbeddingModel, vector_store: VectorStore):
        """
        Initialize RAG engine
        
        Args:
            embedding_model: Embedding model for text to vector conversion
            vector_store: Vector store for document retrieval
        """
        self.embedding_model = embedding_model
        self.vector_store = vector_store
    
    def retrieve(self, query: str, k: int = 3) -> List[str]:
        """
        Retrieve relevant documents for a query
        
        Args:
            query: User query
            k: Number of documents to retrieve
            
        Returns:
            List of relevant document texts
        """
        # Generate query embedding
        query_embedding = self.embedding_model.embed(query)
        
        # Search vector store
        results = self.vector_store.search(query_embedding, k=k)
        
        # Extract text from results
        documents = [result['text'] for result in results]
        
        print(f"📚 Retrieved {len(documents)} documents for query: {query[:50]}...")
        return documents
    
    def retrieve_with_scores(self, query: str, k: int = 3) -> List[Dict]:
        """
        Retrieve relevant documents with similarity scores
        
        Args:
            query: User query
            k: Number of documents to retrieve
            
        Returns:
            List of documents with scores and metadata
        """
        query_embedding = self.embedding_model.embed(query)
        results = self.vector_store.search(query_embedding, k=k)
        return results
    
    def add_documents(self, 
                     documents: List[str], 
                     metadatas: Optional[List[Dict]] = None):
        """
        Add documents to the vector store
        
        Args:
            documents: List of document texts
            metadatas: Optional metadata for each document
        """
        # Generate embeddings for documents
        embeddings = self.embedding_model.embed_batch(documents)
        
        # Add to vector store
        self.vector_store.add_documents(documents, embeddings, metadatas)
        print(f"📄 Added {len(documents)} documents to RAG engine")
    
    def add_document_chunks(self, 
                           document: str, 
                           chunk_size: int = 500, 
                           chunk_overlap: int = 50):
        """
        Split a document into chunks and add to vector store
        
        Args:
            document: Full document text
            chunk_size: Size of each chunk in characters
            chunk_overlap: Overlap between chunks
        """
        # Simple chunking by characters
        chunks = []
        start = 0
        doc_length = len(document)
        
        while start < doc_length:
            end = min(start + chunk_size, doc_length)
            chunks.append(document[start:end])
            start += chunk_size - chunk_overlap
        
        # Add chunks to vector store
        self.add_documents(chunks)
        print(f"📄 Split document into {len(chunks)} chunks")
        
        return chunks