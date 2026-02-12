from typing import Dict, List
from agents.q_agent import QueryAgent
from agents.a_agent import AnswerAgent
from rag.rag_engine import RAGEngine

class AgentController:
    """Orchestrates the multi-agent workflow"""
    
    def __init__(self, q_agent: QueryAgent, a_agent: AnswerAgent, rag_engine: RAGEngine):
        self.q_agent = q_agent
        self.a_agent = a_agent
        self.rag_engine = rag_engine
        
    async def process_query(self, user_query: str) -> Dict:
        # Step 1: Query understanding
        query_analysis = self.q_agent.process(user_query)
        
        # Step 2: Retrieve relevant documents
        retrieved_docs = self.rag_engine.retrieve(
            query_analysis["analyzed_query"],
            k=3
        )
        
        # Step 3: Generate answer
        answer_response = self.a_agent.process(
            user_query,
            retrieved_docs
        )
        
        # Step 4: Iterative refinement if needed
        if answer_response["confidence"] < 0.7:
            answer_response = await self._refine_answer(
                user_query, 
                retrieved_docs,
                answer_response
            )
        
        return {
            "query": user_query,
            "analysis": query_analysis,
            "answer": answer_response["answer"],
            "confidence": answer_response["confidence"],
            "sources": answer_response["sources"],
            "citations": answer_response["citations"]
        }
    
    async def _refine_answer(self, query: str, docs: List[str], prev_response: Dict) -> Dict:
        # Implement refinement logic
        return prev_response