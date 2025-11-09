"""
Evaluation script for testing vector store quality.
Run this to evaluate your RAG system's retrieval performance.
"""
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from src.config import AppConfig
from src.services.initialization import initialize_rag_system
from src.providers import OpenAIModelProvider
from src.rag.vector_store_evaluator import VectorStoreEvaluator, MEDICAL_TEST_QUERIES
from src.rag.evaluation_charts import EvaluationChartGenerator


def main():
    """Run vector store evaluation."""
    print("🚀 Starting Vector Store Evaluation...")
    
    # Load configuration
    config = AppConfig.from_env()
    
    # Initialize RAG system
    print("\n📦 Initializing RAG system...")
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
    
    # Create evaluator (access vector store through hybrid_retriever)
    evaluator = VectorStoreEvaluator(
        vector_store=retriever.hybrid_retriever.vector_store,
        retriever=retriever,
        llm=llm
    )
    
    # Choose test queries
    print("\n📋 Available Test Query Sets:")
    print("  1. Symptom queries")
    print("  2. Treatment queries")
    print("  3. Medication queries")
    print("  4. Prevention queries")
    print("  5. All queries (comprehensive)")
    print("  6. Custom query")
    
    choice = input("\nSelect test set (1-6): ").strip()
    
    if choice == "1":
        test_queries = MEDICAL_TEST_QUERIES["symptom_queries"]
    elif choice == "2":
        test_queries = MEDICAL_TEST_QUERIES["treatment_queries"]
    elif choice == "3":
        test_queries = MEDICAL_TEST_QUERIES["medication_queries"]
    elif choice == "4":
        test_queries = MEDICAL_TEST_QUERIES["prevention_queries"]
    elif choice == "5":
        # All queries
        test_queries = []
        for queries in MEDICAL_TEST_QUERIES.values():
            test_queries.extend(queries)
    elif choice == "6":
        query = input("Enter your custom query: ").strip()
        if query:
            metrics = evaluator.evaluate_single_retrieval(query, top_k=5)
            print("\n" + "="*80)
            print(f"📊 Query: {metrics.query}")
            print(f"  • Results: {metrics.num_results}")
            print(f"  • Avg Score: {metrics.avg_score:.3f}")
            print(f"  • Avg Relevance: {metrics.avg_relevance:.3f}")
            print(f"  • Quality: {metrics.context_quality}")
            print(f"  • Retrieval Time: {metrics.retrieval_time:.3f}s")
            if metrics.missing_info:
                print(f"  • Missing Info: {', '.join(metrics.missing_info)}")
            print("="*80)
        return
    else:
        print("❌ Invalid choice")
        return
    
    print(f"\n🧪 Running evaluation with {len(test_queries)} queries...")
    
    # Run evaluation
    report = evaluator.evaluate_test_queries(test_queries, top_k=5)
    
    # Generate charts
    generate_charts = input("\n📊 Generate visualization charts? (y/n): ").strip().lower()
    if generate_charts == 'y':
        chart_generator = EvaluationChartGenerator(output_dir="evaluation_charts")
        chart_files = chart_generator.generate_all_charts(report, prefix="eval")
        
        # Ask about HTML report
        html_report = input("\n🌐 Generate HTML report with charts? (y/n): ").strip().lower()
        if html_report == 'y':
            chart_generator.create_html_report(report, chart_files)
    
    # Export JSON report
    export = input("\n💾 Export report to JSON? (y/n): ").strip().lower()
    if export == 'y':
        filename = input("Filename (default: evaluation_report.json): ").strip()
        if not filename:
            filename = "evaluation_report.json"
        evaluator.export_report(report, filename)
    
    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()
