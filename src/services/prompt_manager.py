"""
Prompt management utility for constructing well-formatted prompts with RAG context.
Single responsibility: prompt formatting and context structuring.
"""
from typing import Optional


class PromptManager:
    """
    Helper class for constructing well-formatted prompts with RAG context.
    Single responsibility: prompt formatting and context structuring.
    """
    
    @staticmethod
    def format_rag_context(retrieved_chunks: list, max_chunks: int = 3) -> str:
        """
        Format retrieved chunks into structured, source-attributed context.
        
        Args:
            retrieved_chunks: List of retrieved document chunks with metadata
            max_chunks: Maximum number of chunks to include
            
        Returns:
            Formatted context string with source attributions
        """
        if not retrieved_chunks:
            return ""
        
        context_parts = []
        for i, chunk in enumerate(retrieved_chunks[:max_chunks], 1):
            content = chunk.get('document', chunk.get('content', ''))
            metadata = chunk.get('metadata', {})
            source = metadata.get('filename', 'Unknown Source')
            
            # Clean and format content
            content = content.strip()
            context_parts.append(f"[Source {i}: {source}]\n{content}")
        
        return "\n\n".join(context_parts)
    
    @staticmethod
    def construct_prompt(query: str, rag_context: Optional[str] = None) -> str:
        """
        Construct enhanced prompt with structured RAG context.
        
        Pattern: Question → Knowledge Base Reference → Clear Instructions
        
        Args:
            query: Original user query
            rag_context: Formatted context from knowledge base
            
        Returns:
            Enhanced prompt with context or original query if no context
        """
        if not rag_context or not rag_context.strip():
            return query
        
        return f"""USER QUESTION:
{query}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📚 KNOWLEDGE BASE CONTEXT (Use as Primary Source)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{rag_context}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

INSTRUCTIONS:
1. Base your answer primarily on the knowledge base context provided above
2. Cite the specific sources (e.g., "According to Source 1...") when using information
3. If the context doesn't fully answer the question, clearly state what information is available and what is not
4. Maintain a professional and clear tone
5. For medical information, remind users to consult healthcare professionals for personal advice

Please provide a comprehensive answer using the above context."""
