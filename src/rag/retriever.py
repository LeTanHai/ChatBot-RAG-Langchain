"""
Retriever service with hybrid search capabilities.
Combines vector similarity with keyword search for better medical term matching.
"""
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi

from src.core.i_vector_store import IVectorStore


class HybridRetriever:
    """
    Hybrid retrieval combining vector similarity and keyword search.
    Optimized for medical terminology.
    """
    
    def __init__(
        self,
        vector_store: IVectorStore,
        vector_weight: float = 0.85,
        keyword_weight: float = 0.15
    ):
        """
        Initialize hybrid retriever.
        
        Args:
            vector_store: Vector store implementation
            vector_weight: Weight for vector search (0-1) - default 0.85 prioritizes semantic similarity
            keyword_weight: Weight for keyword search (0-1) - default 0.15 for keyword boost
        """
        self.vector_store = vector_store
        self.vector_weight = vector_weight
        self.keyword_weight = keyword_weight
        self._bm25 = None
        self._documents_cache = []
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        use_hybrid: bool = True,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents using hybrid search.
        
        Args:
            query: Search query
            top_k: Number of results to return
            use_hybrid: Whether to use hybrid search (vs pure vector)
            filter: Optional metadata filters
            
        Returns:
            List of relevant documents with scores and metadata
        """
        if not use_hybrid:
            # Pure vector search
            return self.vector_store.similarity_search(query, k=top_k, filter=filter)
        
        # Hybrid search
        # 1. Get vector search results (top 2*k to have buffer)
        vector_results = self.vector_store.similarity_search(
            query, 
            k=min(top_k * 2, 20),
            filter=filter
        )
        
        if not vector_results:
            return []
        
        # 2. Perform BM25 keyword search on vector results
        documents = [r['document'] for r in vector_results]
        tokenized_docs = [doc.lower().split() for doc in documents]
        
        bm25 = BM25Okapi(tokenized_docs)
        tokenized_query = query.lower().split()
        keyword_scores = bm25.get_scores(tokenized_query)
        
        # Normalize keyword scores to 0-1 range
        max_keyword_score = max(keyword_scores) if len(keyword_scores) > 0 else 1.0
        if max_keyword_score == 0:
            max_keyword_score = 1.0
        normalized_keyword_scores = [
            score / max_keyword_score for score in keyword_scores
        ]
        
        # 3. Combine scores
        combined_results = []
        for i, result in enumerate(vector_results):
            # Qdrant with COSINE returns similarity (higher = better, range ~0-1)
            # Use the score directly as it's already similarity
            raw_score = result['score']
            
            # For Qdrant COSINE similarity: score is already 0-1 where 1 = best match
            # If score > 1, it's likely a distance metric, so invert it
            if raw_score > 1.0:
                vector_score = 1 / (1 + raw_score)  # Convert distance to similarity
            else:
                vector_score = raw_score  # Already similarity
            
            keyword_score = normalized_keyword_scores[i]
            
            # Weighted combination (both scores now 0-1)
            combined_score = (
                self.vector_weight * vector_score +
                self.keyword_weight * keyword_score
            )
            
            result['combined_score'] = combined_score
            result['vector_score'] = vector_score
            result['keyword_score'] = keyword_score
            combined_results.append(result)
        
        # 4. Sort by combined score and return top_k
        combined_results.sort(key=lambda x: x['combined_score'], reverse=True)
        
        return combined_results[:top_k]


class MedicalRetriever:
    """
    Specialized retriever for medical queries.
    Adds medical-specific enhancements.
    """
    
    def __init__(self, vector_store: IVectorStore):
        """Initialize medical retriever."""
        self.hybrid_retriever = HybridRetriever(vector_store)
    
    def retrieve_medical_info(
        self,
        query: str,
        category: Optional[str] = None,
        top_k: int = 3
    ) -> Dict[str, Any]:
        """
        Retrieve medical information with category filtering.
        
        Args:
            query: Medical query
            category: Optional category filter (symptoms, medications, etc.)
            top_k: Number of results
            
        Returns:
            Retrieved documents with citations
        """
        # Build filter if category specified
        filter_dict = None
        if category:
            filter_dict = {"category": category}
        
        # Retrieve with hybrid search
        results = self.hybrid_retriever.retrieve(
            query=query,
            top_k=top_k,
            filter=filter_dict
        )
        
        # Add medical-specific formatting
        return self._format_medical_results(results)
    
    def _format_medical_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Format results with medical context."""
        formatted_citations = []
        context_parts = []
        
        for i, result in enumerate(results, 1):
            metadata = result.get('metadata', {})
            doc = result['document']
            
            # Create citation
            source = metadata.get('filename', 'Medical Database')
            category = metadata.get('category', 'general')
            score = result.get('combined_score', result.get('score', 0))
            
            citation = {
                'number': i,
                'source': source,
                'category': category,
                'relevance_score': f"{score:.2f}",
                'text': doc[:200] + "..." if len(doc) > 200 else doc
            }
            formatted_citations.append(citation)
            
            # Add to context with citation marker
            context_parts.append(f"[Source {i}]: {doc}")
        
        return {
            'results': results,  # Raw results for prompt manager
            'documents': results,  # Alias for backward compatibility
            'citations': formatted_citations,
            'context': '\n\n'.join(context_parts),
            'total_results': len(results)
        }
