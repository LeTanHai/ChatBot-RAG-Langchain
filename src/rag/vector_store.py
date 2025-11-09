"""
ChromaDB vector store implementation.
"""
from typing import List, Dict, Any, Optional
import uuid
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from src.core.i_vector_store import IVectorStore


class ChromaVectorStore(IVectorStore):
    """
    ChromaDB implementation of vector store.
    Provides persistent local storage for medical documents.
    """
    
    def __init__(
        self, 
        collection_name: str = "medical_knowledge",
        persist_directory: str = "./data/chroma_db",
        embedding_function: Optional[Embeddings] = None
    ):
        """
        Initialize ChromaDB vector store using LangChain's Chroma wrapper.
        
        Args:
            collection_name: Name of the collection
            persist_directory: Directory to persist the database
            embedding_function: LangChain Embeddings instance (e.g., OpenAIEmbeddings)
        """
        self._collection_name = collection_name
        self._persist_directory = persist_directory
        self._embedding_function = embedding_function
        
        # Use LangChain's Chroma wrapper - it handles embedding function internally
        self._vectorstore = Chroma(
            collection_name=collection_name,
            persist_directory=persist_directory,
            embedding_function=embedding_function
        )
    
    def add_documents(
        self, 
        documents: List[str], 
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> None:
        """Add documents to the vector store."""
        if not documents:
            return
        
        # Generate IDs if not provided
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in documents]
        
        # Use LangChain's add_texts method
        self._vectorstore.add_texts(
            texts=documents,
            metadatas=metadatas,
            ids=ids
        )
    
    def similarity_search(
        self, 
        query: str, 
        k: int = 5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents using vector similarity.
        
        Returns:
            List of dicts with keys: 'document', 'metadata', 'score', 'id'
        """
        # Use LangChain's similarity_search_with_score
        results = self._vectorstore.similarity_search_with_score(
            query=query,
            k=k,
            filter=filter
        )
        
        # Format results to match expected interface
        formatted_results = []
        for doc, score in results:
            formatted_results.append({
                'document': doc.page_content,
                'metadata': doc.metadata,
                'score': score,
                'id': doc.metadata.get('id', None)
            })
        
        return formatted_results
    
    def delete_collection(self) -> None:
        """Delete the entire collection."""
        self._vectorstore.delete_collection()
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection."""
        # Access underlying collection for count
        collection = self._vectorstore._collection
        count = collection.count()
        return {
            "name": self._collection_name,
            "total_documents": count,
            "persist_directory": self._persist_directory
        }