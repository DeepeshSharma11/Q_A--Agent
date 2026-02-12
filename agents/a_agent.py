from typing import Dict, List
from llm.local_llm import LocalLLM
from llm.prompt_templates import ANSWER_GENERATION_TEMPLATE

class AnswerAgent:
    """Agent responsible for generating answers from retrieved context"""
    
    def __init__(self, llm: LocalLLM):
        self.llm = llm
        self.name = "AnswerGenerator"
        
    def process(self, query: str, contexts: List[str]) -> Dict:
        """Generate answer based on retrieved contexts"""
        combined_context = "\n\n".join(contexts)
        prompt = ANSWER_GENERATION_TEMPLATE.format(
            query=query,
            context=combined_context
        )
        
        answer = self.llm.generate(prompt)
        
        return {
            "answer": answer,
            "sources": contexts[:3],
            "confidence": self._calculate_confidence(answer),
            "citations": self._extract_citations(answer)
        }
    
    def _calculate_confidence(self, answer: str) -> float:
        # Implement confidence scoring
        return 0.85
    
    def _extract_citations(self, answer: str) -> List[str]:
        # Extract citations from answer
        return []