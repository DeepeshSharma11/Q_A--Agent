from typing import Dict, List
from llm.local_llm import LocalLLM
from llm.prompt_templates import QUERY_ANALYSIS_TEMPLATE

class QueryAgent:
    """Agent responsible for understanding and decomposing queries"""
    
    def __init__(self, llm: LocalLLM):
        self.llm = llm
        self.name = "QueryAnalyzer"
        
    def process(self, query: str) -> Dict:
        """Analyze query and extract key information"""
        prompt = QUERY_ANALYSIS_TEMPLATE.format(query=query)
        analysis = self.llm.generate(prompt)
        
        return {
            "original_query": query,
            "analyzed_query": analysis,
            "keywords": self._extract_keywords(analysis),
            "query_type": self._determine_type(analysis),
            "confidence": 0.9  # Calculate actual confidence
        }
    
    def _extract_keywords(self, analysis: str) -> List[str]:
        # Extract keywords from analysis
        return analysis.split()[:5]
    
    def _determine_type(self, analysis: str) -> str:
        # Determine query type (factual, comparative, procedural)
        return "factual"