"""
Example: Using the initialization module for different contexts.
Demonstrates proper separation of concerns.
"""
from src.services import initialize_agent_service, initialize_rag_system
from src.config import AppConfig


def example_cli_usage():
    """Example: Initialize agent for CLI application."""
    print("=== CLI Application ===")
    
    # Option 1: Use default initialization
    agent_service = initialize_agent_service()
    
    # Use the agent
    response = agent_service.invoke("What are the symptoms of the common cold?")
    print(f"Response: {response}\n")


def example_custom_config():
    """Example: Initialize with custom configuration."""
    print("=== Custom Configuration ===")
    
    # Load config and modify
    config = AppConfig.from_env()
    # Could modify config here if needed
    
    # Initialize with custom config
    agent_service = initialize_agent_service(config)
    
    response = agent_service.invoke("Hello!")
    print(f"Response: {response}\n")


def example_without_rag():
    """Example: Initialize RAG separately for testing."""
    print("=== Testing RAG Separately ===")
    
    # Initialize just the RAG system
    rag_retriever = initialize_rag_system()
    
    if rag_retriever:
        results = rag_retriever.retrieve_medical_info("cold symptoms", top_k=2)
        print(f"Retrieved {len(results.get('results', []))} results")
        print(f"Context preview: {results.get('context', '')[:200]}...\n")


if __name__ == "__main__":
    print("Demonstrating initialization patterns\n")
    
    # Different usage patterns
    example_cli_usage()
    example_custom_config()
    example_without_rag()
