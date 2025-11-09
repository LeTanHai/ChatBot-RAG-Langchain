"""
Vector store interface for RAG system.
Follows Interface Segregation Principle - only vector store operations.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


class IVectorStore(ABC):
    """Abstract interface for vector store implementations."""
    
    @abstractmethod
    def add_documents(
        self, 
        documents: List[str], 
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> None:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of document texts
            metadatas: Optional metadata for each document
            ids: Optional unique IDs for each document
        """
        pass
    
    @abstractmethod
    def similarity_search(
        self, 
        query: str, 
        k: int = 5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            k: Number of results to return
            filter: Optional metadata filters
            
        Returns:
            List of documents with scores and metadata
        """
        pass
    
    @abstractmethod
    def delete_collection(self) -> None:
        """Delete the entire collection."""
        pass
    
    @abstractmethod
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the collection.
        
        Returns:
            Dictionary with collection statistics
        """
        pass
