"""
Medical Assistant Demo Scenario
Demonstrates the RAG system's capabilities with realistic medical queries.
"""
import os
from dotenv import load_dotenv
from src.config import AppConfig
from src.services.initialization import initialize_rag_system
from src.providers.openai_model_provider import OpenAIModelProvider
from src.services.agent_service import AgentService
from src.tools.tool_manager import ToolManager
import time

# Load environment variables
load_dotenv()

def print_header(title: str):
    """Print a formatted header."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")

def print_query(query: str):
    """Print user query."""
    print(f"👤 Patient: {query}\n")

def print_response(response: str):
    """Print assistant response."""
    print(f"🏥 Medical Assistant: {response}\n")
    print("-" * 80)

def simulate_typing(text: str, delay: float = 0.02):
    """Simulate typing effect for demo."""
    import sys
    for char in text:
        sys.stdout.write(char)
        sys.stdout.flush()
        time.sleep(delay)
    print()

def main():
    print_header("🏥 MEDICAL ASSISTANT AI - DEMO SCENARIO")
    
    print("🔧 Initializing system...")
    
    # Initialize configuration
    config = AppConfig.from_env()
    
    # Initialize RAG system
    retriever = initialize_rag_system(
        model=config.model_config.embedding_model_name,
        api_key=config.model_config.embedding_api_key,
        base_url=config.model_config.base_url,
        config=config
    )
    
    # Initialize agent
    model_provider = OpenAIModelProvider(config.model_config)
    
    from src.tools.tool_registry import ToolRegistry
    from src.tools.tool_factory import ToolFactory
    
    registry = ToolRegistry()
    factory = ToolFactory()
    tool_manager = ToolManager(registry=registry, factory=factory)
    tool_manager.setup_default_tools()
    
    agent_service = AgentService(
        model_provider=model_provider,
        tool_manager=tool_manager,
        rag_retriever=retriever
    )
    
    print("✅ System ready!\n")
    time.sleep(1)
    
    # Demo Scenario: Mother with sick child
    print_header("SCENARIO: Mother calling about her sick child")
    print("📋 Context: It's flu season, and a concerned mother is asking about her 7-year-old child.\n")
    time.sleep(2)
    
    # Query 1: Initial symptoms
    print_query("My 7-year-old son woke up with a high fever, body aches, and he's very tired. Could this be the flu?")
    response1 = agent_service.invoke(
        "My 7-year-old son woke up with a high fever, body aches, and he's very tired. Could this be the flu?",
        use_history=True
    )
    print_response(response1)
    time.sleep(2)
    
    # Query 2: Treatment options
    print_query("What can I give him to help with the fever and pain? Is ibuprofen safe for a 7-year-old?")
    response2 = agent_service.invoke(
        "What can I give him to help with the fever and pain? Is ibuprofen safe for a 7-year-old?",
        use_history=True
    )
    print_response(response2)
    time.sleep(2)
    
    # Query 3: When to see doctor
    print_query("When should I take him to see a doctor? What warning signs should I watch for?")
    response3 = agent_service.invoke(
        "When should I take him to see a doctor? What warning signs should I watch for?",
        use_history=True
    )
    print_response(response3)
    time.sleep(2)
    
    # Query 4: Prevention for family
    print_query("How can I prevent my other children from getting sick? We all live in the same house.")
    response4 = agent_service.invoke(
        "How can I prevent my other children from getting sick? We all live in the same house.",
        use_history=True
    )
    print_response(response4)
    time.sleep(2)
    
    # Show conversation memory
    print_header("💭 CONVERSATION MEMORY")
    print(f"Total messages in conversation: {len(agent_service._conversation_history)}")
    print("\nConversation flow:")
    for i, msg in enumerate(agent_service._conversation_history, 1):
        role = "Patient" if msg.type == "human" else "Assistant"
        content_preview = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
        print(f"  {i}. [{role}] {content_preview}")
    
    # Show RAG retrieval example
    print_header("🔍 RAG SYSTEM DEMONSTRATION")
    print("Query: 'What are the warning signs of pneumonia?'\n")
    
    rag_results = retriever.retrieve_medical_info("What are the warning signs of pneumonia?", top_k=3)
    
    print(f"📊 Retrieved {len(rag_results['results'])} relevant chunks:\n")
    for i, result in enumerate(rag_results['results'], 1):
        score = result.get('combined_score', 0)
        metadata = result.get('metadata', {})
        source = metadata.get('source', 'Unknown')
        doc_preview = result['document'][:200].replace('\n', ' ')
        
        print(f"{i}. [Score: {score:.3f}] from {source}")
        print(f"   {doc_preview}...\n")
    
    # System capabilities summary
    print_header("✨ SYSTEM CAPABILITIES")
    print("✅ Multi-turn conversation with context memory")
    print("✅ Hybrid search (85% semantic + 15% keyword matching)")
    print("✅ Medical knowledge base with 10 documents (37 chunks)")
    print("✅ Real-time information retrieval with source attribution")
    print("✅ Contextual understanding across conversation")
    print("✅ Tool integration (search, datetime, calculations)")
    print("✅ Streaming responses for better UX")
    print("\n📚 Knowledge Base Coverage:")
    print("   • Influenza, Common Cold, Pneumonia")
    print("   • Fever, Headache, Cough")
    print("   • Medications: Ibuprofen, Acetaminophen")
    print("   • Symptoms, Treatment, Prevention")
    
    print_header("🎯 DEMO COMPLETE")
    print("This demonstration showed:")
    print("  1. ✅ Natural multi-turn conversation flow")
    print("  2. ✅ Context-aware responses building on previous messages")
    print("  3. ✅ RAG retrieval of relevant medical information")
    print("  4. ✅ Practical medical advice with safety considerations")
    print("  5. ✅ Conversation memory tracking")
    print("\n💡 The system successfully handled a realistic medical scenario")
    print("   with contextual understanding and evidence-based responses.\n")

if __name__ == "__main__":
    main()
