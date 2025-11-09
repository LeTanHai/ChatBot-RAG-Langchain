"""
Vector store factory for creating vector store instances.
"""
from typing import Optional
from langchain_core.embeddings import Embeddings
from src.core.i_vector_store import IVectorStore
from src.rag.vector_store import ChromaVectorStore
from src.rag.qdrant_vector_store import QdrantVectorStoreImpl


class VectorStoreFactory:
    """
    Factory for creating vector store instances.
    Supports ChromaDB and Qdrant.
    """
    
    @staticmethod
    def create_vector_store(
        store_type: str = "chroma",
        collection_name: str = "medical_knowledge",
        embedding_function: Optional[Embeddings] = None,
        **kwargs
    ) -> IVectorStore:
        """
        Create a vector store instance.
        
        Args:
            store_type: Type of vector store ("chroma" or "qdrant")
            collection_name: Name of the collection
            embedding_function: LangChain Embeddings instance
            **kwargs: Additional arguments specific to each vector store
            
        Returns:
            IVectorStore implementation
            
        Raises:
            ValueError: If store_type is not supported
        """
        store_type = store_type.lower()
        
        if store_type == "chroma":
            return ChromaVectorStore(
                collection_name=collection_name,
                persist_directory=kwargs.get("persist_directory", "./data/chroma_db"),
                embedding_function=embedding_function
            )
        elif store_type == "qdrant":
            return QdrantVectorStoreImpl(
                collection_name=collection_name,
                embedding_function=embedding_function,
                location=kwargs.get("location"),
                url=kwargs.get("url"),
                api_key=kwargs.get("api_key"),
                path=kwargs.get("path", "./data/qdrant_db")
            )
        else:
            raise ValueError(
                f"Unsupported vector store type: {store_type}. "
                f"Supported types: 'chroma', 'qdrant'"
            )
    
    @staticmethod
    def create_qdrant_local(
        collection_name: str = "medical_knowledge",
        embedding_function: Optional[Embeddings] = None,
        path: str = "./data/qdrant_db"
    ) -> IVectorStore:
        """
        Create a local Qdrant vector store.
        
        Args:
            collection_name: Name of the collection
            embedding_function: LangChain Embeddings instance
            path: Local storage path
            
        Returns:
            Qdrant vector store instance
        """
        return VectorStoreFactory.create_vector_store(
            store_type="qdrant",
            collection_name=collection_name,
            embedding_function=embedding_function,
            path=path
        )
    
    @staticmethod
    def create_qdrant_cloud(
        collection_name: str = "medical_knowledge",
        embedding_function: Optional[Embeddings] = None,
        url: str = None,
        api_key: str = None
    ) -> IVectorStore:
        """
        Create a Qdrant Cloud vector store.
        
        Args:
            collection_name: Name of the collection
            embedding_function: LangChain Embeddings instance
            url: Qdrant Cloud URL
            api_key: API key for Qdrant Cloud
            
        Returns:
            Qdrant vector store instance
        """
        if not url or not api_key:
            raise ValueError("Both 'url' and 'api_key' are required for Qdrant Cloud")
        
        return VectorStoreFactory.create_vector_store(
            store_type="qdrant",
            collection_name=collection_name,
            embedding_function=embedding_function,
            url=url,
            api_key=api_key
        )
    
    @staticmethod
    def create_qdrant_memory(
        collection_name: str = "medical_knowledge",
        embedding_function: Optional[Embeddings] = None
    ) -> IVectorStore:
        """
        Create an in-memory Qdrant vector store (for testing).
        
        Args:
            collection_name: Name of the collection
            embedding_function: LangChain Embeddings instance
            
        Returns:
            Qdrant vector store instance
        """
        return VectorStoreFactory.create_vector_store(
            store_type="qdrant",
            collection_name=collection_name,
            embedding_function=embedding_function,
            location=":memory:"
        )
