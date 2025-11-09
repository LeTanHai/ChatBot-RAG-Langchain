"""
Demo script for the Multi-Agent Healthcare System.
Showcases the LangGraph supervisor pattern with specialized medical agents.
"""
from src.config import AppConfig
from src.services.initialization import initialize_agent_service
import time


def print_section(title: str):
    """Print a formatted section header."""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80 + "\n")


def demo_multi_agent_system():
    """Demonstrate the multi-agent healthcare system."""
    
    print_section("🚀 MULTI-AGENT HEALTHCARE SYSTEM DEMO")
    print("This demo showcases the LangGraph supervisor pattern with specialized agents:")
    print("  1. Supervisor Agent - Routes queries and synthesizes responses")
    print("  2. Symptom Checker Agent - Analyzes symptoms and provides differential diagnosis")
    print("  3. Medical Guidance Agent - Provides treatment advice and care recommendations")
    print("  4. Medication Info Agent - Provides drug information and side effects")
    print("\nInitializing system...")
    
    # Initialize the multi-agent service
    config = AppConfig.from_env()
    agent_service = initialize_agent_service(config, use_multi_agent=True)
    
    # Test queries demonstrating different routing scenarios
    test_scenarios = [
        {
            "title": "Scenario 1: Symptom Analysis",
            "query": "I have a fever of 101°F, headache, and body aches for 2 days. What could this be?",
            "expected_agent": "symptom_checker"
        },
        {
            "title": "Scenario 2: Treatment Guidance",
            "query": "How should I treat a common cold at home?",
            "expected_agent": "medical_guidance"
        },
        {
            "title": "Scenario 3: Medication Information",
            "query": "What are the side effects of ibuprofen and when should I not take it?",
            "expected_agent": "medication_info"
        },
        {
            "title": "Scenario 4: Multi-Agent Query",
            "query": "I think I have the flu. What are the symptoms and how do I treat it?",
            "expected_agent": "multiple"
        },
        {
            "title": "Scenario 5: Emergency Detection",
            "query": "I'm having severe chest pain and difficulty breathing",
            "expected_agent": "emergency"
        }
    ]
    
    for scenario in test_scenarios:
        print_section(scenario["title"])
        print(f"📝 Query: {scenario['query']}")
        print(f"🎯 Expected Routing: {scenario['expected_agent']}")
        print("\n⏳ Processing...\n")
        
        start_time = time.time()
        
        # Get detailed response to see workflow execution
        result = agent_service.invoke_with_details(scenario["query"], use_history=False)
        
        elapsed_time = time.time() - start_time
        
        # Display workflow information
        print(f"🔄 Workflow Path: {' → '.join(result['workflow_path'])}")
        print(f"⚠️  Urgency Level: {result['urgency_level']}")
        if result['red_flags']:
            print(f"🚨 Red Flags: {', '.join(result['red_flags'])}")
        print(f"📊 Confidence: {result['confidence_score']:.2f}")
        print(f"⏱️  Processing Time: {elapsed_time:.2f}s")
        
        print("\n" + "-"*80)
        print("💬 AGENT RESPONSES:")
        print("-"*80 + "\n")
        
        # Show individual agent responses
        for agent_name, response in result['agent_responses'].items():
            print(f"🤖 {agent_name.replace('_', ' ').title()}:")
            print(response[:300] + "..." if len(response) > 300 else response)
            print()
        
        print("-"*80)
        print("📋 FINAL SYNTHESIZED RESPONSE:")
        print("-"*80 + "\n")
        print(result['final_response'])
        
        input("\nPress Enter to continue to next scenario...")
    
    # Demonstrate streaming
    print_section("Scenario 6: Streaming Response Demo")
    query = "I have a persistent cough with yellow mucus. Should I be concerned?"
    print(f"📝 Query: {query}")
    print("\n💬 Streaming Response:\n")
    print("-"*80)
    
    for chunk in agent_service.stream(query, use_history=False):
        print(chunk)
        print()  # Add newline between chunks
    
    print("-"*80)
    
    # Show conversation history capability
    print_section("Scenario 7: Conversation Memory Demo")
    print("Demonstrating multi-turn conversation with memory...")
    
    agent_service.clear_conversation_history()
    
    conversation = [
        "I've been feeling tired and have a sore throat",
        "How long should I wait before seeing a doctor?",
        "What can I do at home to feel better?"
    ]
    
    for i, message in enumerate(conversation, 1):
        print(f"\n👤 User (Turn {i}): {message}")
        response = agent_service.invoke(message, use_history=True)
        print(f"🤖 Assistant: {response[:200]}...")
        
        if i < len(conversation):
            time.sleep(1)  # Brief pause between turns
    
    # Show conversation summary
    summary = agent_service.get_conversation_summary()
    print(f"\n📊 Conversation Summary:")
    print(f"   Total messages: {summary['total_messages']}")
    print(f"   User messages: {summary['user_messages']}")
    print(f"   AI messages: {summary['ai_messages']}")
    print(f"   Conversation turns: {summary['conversation_turns']}")
    
    print_section("✅ DEMO COMPLETE")
    print("The multi-agent healthcare system successfully demonstrated:")
    print("  ✓ Intelligent query routing to specialized agents")
    print("  ✓ Emergency detection and triage")
    print("  ✓ Multi-agent collaboration for complex queries")
    print("  ✓ Response synthesis from multiple agents")
    print("  ✓ Streaming responses for real-time interaction")
    print("  ✓ Conversation memory for multi-turn dialogs")
    print("\nReady for AI Hackathon! 🏆")


if __name__ == "__main__":
    try:
        demo_multi_agent_system()
    except KeyboardInterrupt:
        print("\n\n⚠️  Demo interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error during demo: {e}")
        import traceback
        traceback.print_exc()
