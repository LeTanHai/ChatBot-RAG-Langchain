"""
Service initialization module - handles startup configuration and dependency setup.
Separates infrastructure initialization from UI layer.
"""
from typing import Optional
from src.config import AppConfig
from src.providers import OpenAIModelProvider
from src.tools import ToolRegistry, ToolFactory, ToolManager
from src.services.agent_service import AgentService
from src.services.multi_agent_service import MultiAgentHealthcareService
from src.rag.vector_store_factory import VectorStoreFactory
from src.rag.document_loader import MedicalDocumentLoader
from src.rag.retriever import MedicalRetriever
from langchain_openai import OpenAIEmbeddings


def initialize_rag_system(
    model: Optional[str] = None, 
    api_key: Optional[str] = None, 
    base_url: Optional[str] = None,
    config: Optional[AppConfig] = None
) -> Optional[MedicalRetriever]:
    """
    Initialize RAG system with vector store and retriever.
    
    Args:
        model: Embedding model name
        api_key: OpenAI API key for embeddings
        base_url: Custom base URL for OpenAI-compatible endpoints
        config: Application configuration (for vector store settings)
    
    Returns:
        MedicalRetriever instance or None if initialization fails
    """
    try:
        print("🔧 Initializing RAG system...")

        # Create single LangChain OpenAI embeddings instance
        embeddings = OpenAIEmbeddings(
            model=model,
            api_key=api_key,
            base_url=base_url
        )
        
        # Get vector store configuration
        if config is None:
            config = AppConfig.from_env()
        
        vs_config = config.vector_store_config
        
        # Initialize vector store using factory
        print(f"📦 Using {vs_config.store_type.upper()} vector store")
        
        if vs_config.store_type == "qdrant":
            # Qdrant configuration
            if vs_config.qdrant_url and vs_config.qdrant_api_key:
                print(f"🌐 Connecting to Qdrant Cloud: {vs_config.qdrant_url}")
                vector_store = VectorStoreFactory.create_qdrant_cloud(
                    collection_name=vs_config.collection_name,
                    embedding_function=embeddings,
                    url=vs_config.qdrant_url,
                    api_key=vs_config.qdrant_api_key
                )
            elif vs_config.qdrant_location == ":memory:":
                print("💾 Using Qdrant in-memory mode")
                vector_store = VectorStoreFactory.create_qdrant_memory(
                    collection_name=vs_config.collection_name,
                    embedding_function=embeddings
                )
            else:
                print(f"💾 Using Qdrant local persistent: {vs_config.qdrant_path}")
                vector_store = VectorStoreFactory.create_qdrant_local(
                    collection_name=vs_config.collection_name,
                    embedding_function=embeddings,
                    path=vs_config.qdrant_path
                )
        else:
            # ChromaDB (default)
            print(f"💾 Using ChromaDB: {vs_config.chroma_persist_directory}")
            vector_store = VectorStoreFactory.create_vector_store(
                store_type="chroma",
                collection_name=vs_config.collection_name,
                embedding_function=embeddings,
                persist_directory=vs_config.chroma_persist_directory
            )
        
        # Check if we need to load documents
        # vector_store.delete_collection()
        stats = vector_store.get_collection_stats()
        if stats['total_documents'] == 0:
            print("📚 Loading documents into vector store...")
            # Pass the LangChain embeddings instance to document loader for semantic chunking
            loader = MedicalDocumentLoader(
                chunk_size=500,
                chunk_overlap=100,
                splitting_strategy="hybrid",
                embeddings=embeddings
            )
            
            chunks = loader.load_directory("data/medical_docs")
            
            if chunks:
                texts = [chunk.text for chunk in chunks]
                metadatas = [chunk.metadata for chunk in chunks]
                ids = [chunk.chunk_id for chunk in chunks]
                
                # Filter complex metadata (lists, dicts, etc) that ChromaDB can't handle
                filtered_metadatas = []
                for metadata in metadatas:
                    filtered = {}
                    for key, value in metadata.items():
                        # Only keep simple types that ChromaDB supports
                        if isinstance(value, (str, int, float, bool)) or value is None:
                            filtered[key] = value
                        elif isinstance(value, list) and value:
                            # Convert lists to comma-separated strings
                            filtered[key] = ", ".join(str(v) for v in value)
                    filtered_metadatas.append(filtered)
                
                print(f"  ➕ Adding {len(chunks)} document chunks to vector store...")
                vector_store.add_documents(
                    documents=texts,
                    metadatas=filtered_metadatas,
                    ids=ids
                )
                print(f"✅ Loaded {len(chunks)} document chunks")
            else:
                print("⚠️ No documents found in data/medical_docs/")
        else:
            print(f"✅ Vector store ready with {stats['total_documents']} documents")
        
        # Initialize retriever
        retriever = MedicalRetriever(vector_store=vector_store)
        print("✅ RAG system initialized successfully")
        return retriever
        
    except Exception as e:
        print(f"⚠️ RAG initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def initialize_agent_service(config: Optional[AppConfig] = None, use_multi_agent: bool = True) -> AgentService:
    """
    Initialize agent service with all dependencies.
    
    Args:
        config: Application configuration. If None, loads from environment.
        use_multi_agent: If True, use LangGraph multi-agent system; if False, use simple agent
        
    Returns:
        Fully initialized AgentService instance (or MultiAgentHealthcareService)
    """
    # Load configuration
    if config is None:
        config = AppConfig.from_env()
    
    # Setup model provider
    model_provider = OpenAIModelProvider(config.model_config)
    
    # Initialize RAG retriever with API credentials and config
    rag_retriever = initialize_rag_system(
        model=config.model_config.embedding_model_name,
        api_key=config.model_config.embedding_api_key,
        base_url=config.model_config.base_url,
        config=config
    )
    
    if use_multi_agent:
        # Use LangGraph multi-agent system with supervisor pattern
        print("🤖 Initializing Multi-Agent Healthcare System with LangGraph...")
        agent_service = MultiAgentHealthcareService(
            model_provider=model_provider,
            rag_retriever=rag_retriever
        )
        print("✅ Multi-Agent Healthcare System initialized successfully")
        print("   - Supervisor Agent (routing & synthesis)")
        print("   - Symptom Checker Agent (diagnosis)")
        print("   - Medical Guidance Agent (treatment)")
        print("   - Medication Info Agent (drugs)")
    else:
        # Use simple agent with tools (original implementation)
        print("🤖 Initializing Simple Agent System...")
        tool_registry = ToolRegistry()
        tool_factory = ToolFactory()
        tool_manager = ToolManager(tool_registry, tool_factory)
        tool_manager.setup_default_tools()
        
        agent_service = AgentService(
            model_provider=model_provider,
            tool_manager=tool_manager,
            rag_retriever=rag_retriever
        )
        print("✅ Simple Agent service initialized successfully")
    
    return agent_service
