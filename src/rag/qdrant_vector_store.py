"""
Qdrant vector store implementation.
"""
from typing import List, Dict, Any, Optional
import uuid
from langchain_qdrant import QdrantVectorStore
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from src.core.i_vector_store import IVectorStore


class QdrantVectorStoreImpl(IVectorStore):
    """
    Qdrant implementation of vector store.
    Supports both local and cloud Qdrant instances.
    """
    
    def __init__(
        self, 
        collection_name: str = "medical_knowledge",
        embedding_function: Optional[Embeddings] = None,
        location: Optional[str] = None,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        path: Optional[str] = "./data/qdrant_db"
    ):
        """
        Initialize Qdrant vector store.
        
        Args:
            collection_name: Name of the collection
            embedding_function: LangChain Embeddings instance
            location: Use ":memory:" for in-memory, None for persistent local
            url: Qdrant Cloud URL (e.g., "https://xyz.cloud.qdrant.io")
            api_key: API key for Qdrant Cloud
            path: Local storage path (default: "./data/qdrant_db")
        """
        self._collection_name = collection_name
        self._embedding_function = embedding_function
        
        # Determine connection mode
        if url and api_key:
            # Cloud mode
            print(f"🌐 Connecting to Qdrant Cloud: {url}")
            self._client = QdrantClient(url=url, api_key=api_key)
        elif location == ":memory:":
            # In-memory mode
            print("💾 Using Qdrant in-memory mode")
            self._client = QdrantClient(location=":memory:")
        else:
            # Local persistent mode
            print(f"💾 Using Qdrant local persistent mode: {path}")
            self._client = QdrantClient(path=path)
        
        # Get embedding dimension
        if embedding_function:
            # Test embedding to get dimension
            test_embedding = embedding_function.embed_query("test")
            vector_size = len(test_embedding)
        else:
            # Default to common OpenAI embedding size
            vector_size = 1536
        
        # Create collection if it doesn't exist
        try:
            self._client.get_collection(collection_name)
            print(f"✅ Collection '{collection_name}' exists")
        except Exception:
            print(f"📦 Creating collection '{collection_name}' with vector size {vector_size}")
            self._client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE
                )
            )
        
        # Initialize LangChain's Qdrant wrapper
        self._vectorstore = QdrantVectorStore(
            client=self._client,
            collection_name=collection_name,
            embedding=embedding_function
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
        print(f"✅ Added {len(documents)} documents to Qdrant collection '{self._collection_name}'")
    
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
                'score': float(score),  # Ensure score is float
                'id': doc.metadata.get('id', None)
            })
        
        return formatted_results
    
    def delete_collection(self) -> None:
        """Delete the entire collection."""
        self._client.delete_collection(collection_name=self._collection_name)
        print(f"🗑️  Deleted collection '{self._collection_name}'")
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection."""
        collection_info = self._client.get_collection(self._collection_name)
        return {
            "name": self._collection_name,
            "total_documents": collection_info.points_count,
            "vector_size": collection_info.config.params.vectors.size,
            "distance_metric": collection_info.config.params.vectors.distance.name
        }
