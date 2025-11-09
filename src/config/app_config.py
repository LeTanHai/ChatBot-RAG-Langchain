"""
Application configuration management.
"""
import os
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv
from .model_config import ModelConfig


@dataclass(frozen=True)
class VectorStoreConfig:
    """Vector store configuration."""
    store_type: str = "chroma"  # "chroma" or "qdrant"
    collection_name: str = "medical_knowledge"
    # ChromaDB settings
    chroma_persist_directory: str = "./data/chroma_db"
    # Qdrant settings
    qdrant_path: str = "./data/qdrant_db"
    qdrant_url: Optional[str] = None  # For Qdrant Cloud
    qdrant_api_key: Optional[str] = None  # For Qdrant Cloud
    qdrant_location: Optional[str] = None  # ":memory:" for in-memory


@dataclass(frozen=True)
class AppConfig:
    """Main application configuration."""
    model_config: ModelConfig
    vector_store_config: VectorStoreConfig
    debug: bool = False
    
    @classmethod
    def from_env(cls) -> "AppConfig":
        """Create configuration from environment variables."""
        load_dotenv()
        
        api_key = os.getenv("OPENAI_API_KEY")
        embedding_api_key = os.getenv("OPENAI_API_EMBEDDINGS_KEY")
        embedding_model_name = os.getenv("EMBEDDING_MODEL_NAME")
        base_url = os.getenv("BASE_URL", "https://aiportalapi.stu-platform.live/jpe")
        model_name = os.getenv("MODEL_NAME", "gpt-4.1-mini")
        temperature = float(os.getenv("TEMPERATURE", "0"))
        debug = os.getenv("DEBUG", "false").lower() == "true"
        
        model_config = ModelConfig(
            base_url=base_url,
            api_key=api_key,
            embedding_api_key=embedding_api_key,
            embedding_model_name=embedding_model_name,
            model_name=model_name,
            temperature=temperature
        )
        
        model_config.validate()
        
        # Vector store configuration
        vector_store_config = VectorStoreConfig(
            store_type=os.getenv("VECTOR_STORE_TYPE", "qdrant"),
            collection_name=os.getenv("VECTOR_STORE_COLLECTION", "medical_knowledge"),
            chroma_persist_directory=os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db"),
            qdrant_path=os.getenv("QDRANT_PATH", "./data/qdrant_db"),
            qdrant_url=os.getenv("QDRANT_URL"),
            qdrant_api_key=os.getenv("QDRANT_API_KEY"),
            qdrant_location=os.getenv("QDRANT_LOCATION")
        )
        
        return cls(
            model_config=model_config, 
            vector_store_config=vector_store_config,
            debug=debug
        )
