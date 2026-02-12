QUERY_ANALYSIS_TEMPLATE = """
You are a Query Analysis Agent. Analyze the following user query and extract:
1. Main topic and subtopics
2. Key entities mentioned
3. Query intent (factual, comparative, procedural)
4. Required context type

User Query: {query}

Provide a structured analysis:
"""

ANSWER_GENERATION_TEMPLATE = """
You are an Answer Generation Agent. Using the provided context, answer the user's query accurately and concisely.

Context:
{context}

User Query: {query}

Provide a comprehensive answer with citations to the context:
"""

REFLECTION_TEMPLATE = """
You are a Reflection Agent. Review the previous answer and identify:
1. Any missing information
2. Potential inaccuracies
3. Areas for improvement

Previous Answer: {answer}
User Query: {query}

Reflection:
"""