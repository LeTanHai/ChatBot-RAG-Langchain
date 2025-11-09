"""
Diagnostic script to check RAG system health.
"""
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

# Load environment
load_dotenv()

# Import after loading env
from src.rag.document_loader import MedicalDocumentLoader
from src.rag.vector_store_factory import VectorStoreFactory
from src.config import AppConfig

def main():
    print("🔍 RAG System Diagnostic")
    print("=" * 80)
    
    # 1. Check document files
    print("\n📁 Checking document files...")
    docs_dir = Path("data/medical_docs")
    if not docs_dir.exists():
        print(f"❌ Directory not found: {docs_dir}")
        return
    
    files = list(docs_dir.glob("*.md"))
    print(f"✅ Found {len(files)} markdown files:")
    for f in files:
        size = f.stat().st_size
        print(f"  • {f.name} ({size} bytes)")
    
    # 2. Test document loading
    print("\n📚 Testing document loading...")
    config = AppConfig.from_env()
    
    # Initialize embeddings
    embeddings = OpenAIEmbeddings(
        model=config.model_config.embedding_model_name,
        openai_api_key=config.model_config.embedding_api_key,
        base_url=config.model_config.base_url
    )
    
    loader = MedicalDocumentLoader(
        chunk_size=500,
        chunk_overlap=100,
        splitting_strategy="hybrid",
        embeddings=embeddings
    )
    
    chunks = loader.load_directory(str(docs_dir))
    print(f"✅ Loaded {len(chunks)} chunks")
    
    if chunks:
        print(f"\n📄 Sample chunk:")
        print(f"  • Text: {chunks[0].text[:200]}...")
        print(f"  • Metadata: {chunks[0].metadata}")
        print(f"  • Token count: {chunks[0].metadata.get('token_count', 'N/A')}")
    
    # 3. Test vector store
    print("\n💾 Testing vector store...")
    vs_config = config.vector_store_config
    
    print(f"  • Store type: {vs_config.store_type}")
    print(f"  • Collection: {vs_config.collection_name}")
    
    vector_store = VectorStoreFactory.create_vector_store(
        store_type=vs_config.store_type,
        collection_name=vs_config.collection_name,
        embedding_function=embeddings,
        config=vs_config
    )
    
    # Check if vector store has data
    try:
        stats = vector_store.get_collection_stats()
        print(f"✅ Vector store stats: {stats}")
        
        if stats.get('total_documents', 0) == 0:
            print("\n⚠️  Vector store is EMPTY! Loading documents...")
            
            # Add documents to vector store
            texts = [chunk.text for chunk in chunks]
            metadatas = [chunk.metadata for chunk in chunks]
            ids = [chunk.chunk_id for chunk in chunks]
            
            vector_store.add_documents(texts, metadatas, ids)
            
            # Check again
            stats = vector_store.get_collection_stats()
            print(f"✅ After loading: {stats}")
    except Exception as e:
        print(f"❌ Error checking vector store: {e}")
    
    # 4. Test retrieval
    print("\n🔎 Testing retrieval...")
    test_queries = [
        "What are the symptoms of influenza?",
        "What are the side effects of ibuprofen?",
        "How to treat a common cold?"
    ]
    
    for query in test_queries:
        print(f"\n  Query: '{query}'")
        results = vector_store.similarity_search(query, k=3)
        print(f"  Results: {len(results)}")
        
        if results:
            for i, result in enumerate(results, 1):
                score = result.get('score', 0)
                doc = result.get('document', '')
                print(f"    {i}. Score: {score:.4f} | {doc[:100]}...")
        else:
            print("    ❌ No results found!")
    
    print("\n" + "=" * 80)
    print("✅ Diagnostic complete!")

if __name__ == "__main__":
    main()
