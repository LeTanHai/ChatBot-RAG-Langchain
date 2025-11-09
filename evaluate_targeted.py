"""
Targeted evaluation for current knowledge base.
Only tests queries that can be answered with available documents.
"""
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from src.config import AppConfig
from src.services.initialization import initialize_rag_system
from src.providers import OpenAIModelProvider
from src.rag.vector_store_evaluator import VectorStoreEvaluator


# Queries that SHOULD work with your current KB (flu, cold, ibuprofen)
TARGETED_QUERIES = [
    # Flu queries
    "What are the symptoms of influenza?",
    "How long does the flu last?",
    "What complications can flu cause?",
    "How is influenza transmitted?",
    
    # Cold queries
    "What are the symptoms of a common cold?",
    "How long does a cold last?",
    "What causes the common cold?",
    "How to treat a common cold?",
    "How do I know if I have a cold or flu?",
    
    # Ibuprofen queries
    "What are the side effects of ibuprofen?",
    "What is the correct dosage for ibuprofen?",
    "What are the contraindications for ibuprofen?",
    "How does ibuprofen work?",
    "Is ibuprofen safe during pregnancy?",
]


def main():
    """Run targeted evaluation."""
    print("🎯 Targeted Vector Store Evaluation")
    print("Testing queries that match your current knowledge base\n")
    
    # Load configuration
    config = AppConfig.from_env()
    
    # Initialize RAG system
    print("📦 Initializing RAG system...")
    retriever = initialize_rag_system(
        model=config.model_config.embedding_model_name,
        api_key=config.model_config.embedding_api_key,
        base_url=config.model_config.base_url,
        config=config
    )
    
    if not retriever:
        print("❌ Failed to initialize RAG system")
        return
    
    # Initialize LLM for evaluation
    model_provider = OpenAIModelProvider(config.model_config)
    llm = model_provider.get_model()
    
    # Create evaluator
    evaluator = VectorStoreEvaluator(
        vector_store=retriever.hybrid_retriever.vector_store,
        retriever=retriever,
        llm=llm
    )
    
    print(f"\n🧪 Running evaluation with {len(TARGETED_QUERIES)} targeted queries...")
    print("(These queries should be answerable with your flu, cold, ibuprofen docs)\n")
    
    # Run evaluation
    report = evaluator.evaluate_test_queries(TARGETED_QUERIES, top_k=3)
    
    print("\n" + "="*80)
    print("✅ Evaluation complete!")
    print("="*80)


if __name__ == "__main__":
    main()
