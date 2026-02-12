import os
import json
from typing import List, Dict, Any, Optional
import numpy as np

class VectorStore:
    """Vector store for document embeddings"""
    
    def __init__(self, persist_directory: str = "./data/vector_store"):
        """
        Initialize vector store
        
        Args:
            persist_directory: Directory to persist vector store data
        """
        self.persist_directory = persist_directory
        self.documents = []
        self.embeddings = []
        self.metadata = []
        self.ids = []
        
        # Create directory if it doesn't exist
        os.makedirs(persist_directory, exist_ok=True)
        
        # Load existing data if available
        self._load()
    
    def add_documents(self, 
                     documents: List[str], 
                     embeddings: List[List[float]],
                     metadatas: Optional[List[Dict]] = None,
                     ids: Optional[List[str]] = None):
        """
        Add documents to vector store
        
        Args:
            documents: List of document texts
            embeddings: List of embedding vectors
            metadatas: Optional metadata for each document
            ids: Optional IDs for each document
        """
        start_idx = len(self.documents)
        
        for i, (doc, emb) in enumerate(zip(documents, embeddings)):
            doc_id = ids[i] if ids else f"doc_{start_idx + i}"
            
            self.documents.append(doc)
            self.embeddings.append(emb)
            self.metadata.append(metadatas[i] if metadatas else {})
            self.ids.append(doc_id)
        
        # Persist to disk
        self._save()
        print(f"✅ Added {len(documents)} documents to vector store")
    
    def search(self, query_embedding: List[float], k: int = 3) -> List[Dict]:
        """
        Search for similar documents
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            
        Returns:
            List of documents with similarity scores
        """
        if not self.embeddings:
            return []
        
        # Convert to numpy for efficient computation
        query_emb = np.array(query_embedding)
        doc_embs = np.array(self.embeddings)
        
        # Compute cosine similarity
        query_norm = np.linalg.norm(query_emb)
        doc_norms = np.linalg.norm(doc_embs, axis=1)
        
        similarities = np.dot(doc_embs, query_emb) / (doc_norms * query_norm + 1e-8)
        
        # Get top k indices
        top_indices = np.argsort(similarities)[-k:][::-1]
        
        results = []
        for idx in top_indices:
            results.append({
                'id': self.ids[idx],
                'text': self.documents[idx],
                'score': float(similarities[idx]),
                'metadata': self.metadata[idx]
            })
        
        return results
    
    def delete(self, ids: List[str]):
        """Delete documents by IDs"""
        indices_to_delete = []
        for doc_id in ids:
            try:
                idx = self.ids.index(doc_id)
                indices_to_delete.append(idx)
            except ValueError:
                print(f"⚠️ Document ID {doc_id} not found")
        
        # Remove in reverse order to maintain indices
        for idx in sorted(indices_to_delete, reverse=True):
            del self.documents[idx]
            del self.embeddings[idx]
            del self.metadata[idx]
            del self.ids[idx]
        
        self._save()
        print(f"✅ Deleted {len(indices_to_delete)} documents")
    
    def _save(self):
        """Save vector store to disk"""
        try:
            data = {
                'documents': self.documents,
                'embeddings': self.embeddings,
                'metadata': self.metadata,
                'ids': self.ids
            }
            
            # Save embeddings separately as numpy array for efficiency
            embeddings_path = os.path.join(self.persist_directory, 'embeddings.npy')
            np.save(embeddings_path, np.array(self.embeddings))
            
            # Save metadata as JSON
            metadata_path = os.path.join(self.persist_directory, 'metadata.json')
            with open(metadata_path, 'w') as f:
                json.dump({
                    'documents': self.documents,
                    'metadata': self.metadata,
                    'ids': self.ids
                }, f)
                
        except Exception as e:
            print(f"❌ Failed to save vector store: {e}")
    
    def _load(self):
        """Load vector store from disk"""
        try:
            metadata_path = os.path.join(self.persist_directory, 'metadata.json')
            embeddings_path = os.path.join(self.persist_directory, 'embeddings.npy')
            
            if os.path.exists(metadata_path) and os.path.exists(embeddings_path):
                with open(metadata_path, 'r') as f:
                    data = json.load(f)
                
                self.documents = data['documents']
                self.metadata = data['metadata']
                self.ids = data['ids']
                
                # Load embeddings
                self.embeddings = np.load(embeddings_path).tolist()
                
                print(f"✅ Loaded {len(self.documents)} documents from vector store")
        except Exception as e:
            print(f"⚠️ No existing vector store found: {e}")
    
    def count(self) -> int:
        """Get number of documents in vector store"""
        return len(self.documents)
    
    def clear(self):
        """Clear all documents from vector store"""
        self.documents = []
        self.embeddings = []
        self.metadata = []
        self.ids = []
        self._save()
        print("✅ Vector store cleared")