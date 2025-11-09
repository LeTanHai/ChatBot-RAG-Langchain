"""
Quick script to inspect ChromaDB contents and verify data quality with visualizations.
"""
from src.config import AppConfig
from src.rag.vector_store import ChromaVectorStore
from langchain_openai import OpenAIEmbeddings
import matplotlib
matplotlib.use('TkAgg')  # Use interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from collections import Counter
import numpy as np

def main():
    print("🔍 Checking ChromaDB contents...\n")
    
    # Load config
    config = AppConfig.from_env()
    
    # Initialize embeddings
    embeddings = OpenAIEmbeddings(
        model=config.model_config.embedding_model_name,
        api_key=config.model_config.embedding_api_key,
        base_url=config.model_config.base_url
    )
    
    # Connect to vector store
    vector_store = ChromaVectorStore(
        collection_name="medical_knowledge",
        persist_directory="./data/chroma_db",
        embedding_function=embeddings
    )
    
    # Get collection stats
    stats = vector_store.get_collection_stats()
    print(f"📊 Collection Stats:")
    print(f"   Total documents: {stats['total_documents']}")
    
    # Test search with sample queries
    test_queries = [
        "What are symptoms of common cold?",
        "Tell me about ibuprofen",
        "How to treat influenza?",
        "Trưởng nhóm"
    ]
    
    print("🔍 Testing retrieval with sample queries:\n")
    for query in test_queries:
        print(f"Query: '{query}'")
        results = vector_store.similarity_search(query, k=2)
        
        if results:
            for i, result in enumerate(results, 1):
                doc = result['document']
                score = result['score']
                print(f"  Result {i} (score: {score:.4f}):")
                print(f"    Content: {doc[:150]}...")
                print()
        else:
            print("  ❌ No results found\n")
    
    # Show all documents (first 100 chars of each)
    print("\n📚 Sample of stored documents:")
    print("-" * 80)
    
    try:
        # Get raw collection to peek at stored data
        collection = vector_store._vectorstore._collection
        all_data = collection.get(limit=10)
        
        if all_data and 'documents' in all_data:
            for i, (doc_id, doc_text, metadata) in enumerate(zip(
                all_data['ids'],
                all_data['documents'],
                all_data['metadatas']
            ), 1):
                print(f"\n{i}. ID: {doc_id}")
                print(f"   Text: {doc_text[:100]}...")
                print(f"   Metadata: {metadata}")
        else:
            print("No documents found in collection")
            
    except Exception as e:
        print(f"⚠️ Error accessing raw collection: {e}")
    
    print("\n" + "=" * 80)
    print("✅ ChromaDB inspection complete!")
    
    # Generate visualizations
    print("\n📊 Generating visualizations...")
    generate_visualizations(vector_store)

def generate_visualizations(vector_store):
    """Generate charts and diagrams for ChromaDB data."""
    try:
        collection = vector_store._vectorstore._collection
        all_data = collection.get()
        
        if not all_data or 'documents' not in all_data:
            print("No data to visualize")
            return
        
        # Set style
        sns.set_style("whitegrid")
        fig = plt.figure(figsize=(16, 12))
        
        # 1. Document count by source
        metadatas = all_data['metadatas']
        sources = [m.get('source', 'Unknown') for m in metadatas]
        source_counts = Counter(sources)
        
        ax1 = plt.subplot(2, 3, 1)
        plt.bar(source_counts.keys(), source_counts.values(), color='skyblue', edgecolor='navy')
        plt.xlabel('Document Source', fontsize=10)
        plt.ylabel('Number of Chunks', fontsize=10)
        plt.title('Documents Distribution by Source', fontsize=12, fontweight='bold')
        plt.xticks(rotation=45, ha='right', fontsize=8)
        plt.tight_layout()
        
        # 2. Chunk size distribution
        documents = all_data['documents']
        chunk_lengths = [len(doc) for doc in documents]
        
        ax2 = plt.subplot(2, 3, 2)
        plt.hist(chunk_lengths, bins=20, color='lightcoral', edgecolor='darkred', alpha=0.7)
        plt.xlabel('Chunk Length (characters)', fontsize=10)
        plt.ylabel('Frequency', fontsize=10)
        plt.title('Document Chunk Size Distribution', fontsize=12, fontweight='bold')
        plt.axvline(np.mean(chunk_lengths), color='red', linestyle='--', label=f'Mean: {np.mean(chunk_lengths):.0f}')
        plt.legend()
        
        # 3. Top keywords frequency
        all_text = ' '.join(documents).lower()
        # Simple keyword extraction (remove common words)
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'is', 'are', 'was', 'were', 'be', 'been', 'being'}
        words = [w for w in all_text.split() if len(w) > 4 and w not in stop_words]
        word_counts = Counter(words).most_common(15)
        
        ax3 = plt.subplot(2, 3, 3)
        words_list, counts_list = zip(*word_counts) if word_counts else ([], [])
        plt.barh(words_list, counts_list, color='lightgreen', edgecolor='darkgreen')
        plt.xlabel('Frequency', fontsize=10)
        plt.ylabel('Keywords', fontsize=10)
        plt.title('Top 15 Keywords in Documents', fontsize=12, fontweight='bold')
        plt.gca().invert_yaxis()
        
        # 4. Test query similarity scores
        test_queries = [
            "common cold symptoms",
            "ibuprofen dosage",
            "influenza treatment",
            "Thành viên nhóm Lomcom"
        ]
        
        ax4 = plt.subplot(2, 3, 4)
        query_results = {}
        for query in test_queries:
            results = vector_store.similarity_search(query, k=5)
            if results:
                scores = [result['score'] for result in results]
                query_results[query[:20]] = np.mean(scores)
        
        if query_results:
            plt.bar(query_results.keys(), query_results.values(), color='plum', edgecolor='purple')
            plt.xlabel('Query', fontsize=10)
            plt.ylabel('Avg Similarity Score', fontsize=10)
            plt.title('Average Retrieval Quality (Similarity Scores)', fontsize=12, fontweight='bold')
            plt.xticks(rotation=45, ha='right', fontsize=8)
            plt.ylim(0, 1)
        
        # 5. Chunk index distribution
        chunk_indices = [m.get('chunk_index', 0) for m in metadatas if 'chunk_index' in m]
        
        ax5 = plt.subplot(2, 3, 5)
        if chunk_indices:
            plt.hist(chunk_indices, bins=max(chunk_indices)+1 if chunk_indices else 10, 
                    color='lightsalmon', edgecolor='darkorange', alpha=0.7)
            plt.xlabel('Chunk Index', fontsize=10)
            plt.ylabel('Frequency', fontsize=10)
            plt.title('Chunk Index Distribution', fontsize=12, fontweight='bold')
        else:
            plt.text(0.5, 0.5, 'No chunk index data', ha='center', va='center')
        
        # 6. Summary statistics table
        ax6 = plt.subplot(2, 3, 6)
        ax6.axis('tight')
        ax6.axis('off')
        
        stats_data = [
            ['Total Documents', len(documents)],
            ['Unique Sources', len(source_counts)],
            ['Avg Chunk Length', f"{np.mean(chunk_lengths):.0f}"],
            ['Min Chunk Length', min(chunk_lengths)],
            ['Max Chunk Length', max(chunk_lengths)],
            ['Total Words', len(all_text.split())],
            ['Unique Words', len(set(words))]
        ]
        
        table = ax6.table(cellText=stats_data, colLabels=['Metric', 'Value'],
                         cellLoc='left', loc='center',
                         colColours=['lightblue']*2)
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        plt.title('ChromaDB Summary Statistics', fontsize=12, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        # Show the plot directly
        print("✅ Displaying visualization...")
        plt.show()
        
    except Exception as e:
        print(f"⚠️ Error generating visualizations: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
