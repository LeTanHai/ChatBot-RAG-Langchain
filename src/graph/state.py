"""
Healthcare assistant state definition for LangGraph.
Defines the shared state structure used across all nodes in the supervisor workflow.
"""
from typing import TypedDict, List, Dict, Annotated, Literal
from langchain_core.messages import BaseMessage
from operator import add


class HealthcareState(TypedDict):
    """
    Shared state for the healthcare assistant workflow.
    
    This state flows through the supervisor and all specialized agents,
    accumulating information at each step.
    """
    # Conversation context
    messages: Annotated[List[BaseMessage], add]  # Accumulated messages
    query: str  # Current user query
    
    # Routing & intent
    intent: Literal["symptom", "guidance", "medication", "multi", "emergency"]
    urgency_level: Literal["low", "medium", "high", "emergency"]
    next_agent: str  # Which agent to call next: "symptom_checker", "medical_guidance", "medication_info", "FINISH"
    remaining_agents: List[str]  # Queue of agents still to be called
    execute_parallel: bool  # Whether to execute multiple agents in parallel
    
    # Agent outputs
    agent_responses: Dict[str, str]  # {agent_name: response}
    workflow_path: Annotated[List[str], add]  # Track which agents were called
    
    # RAG system
    documents: List[Dict]  # Retrieved documents with metadata
    document_sources: List[str]  # Source citations
    
    # Safety & compliance
    red_flags: List[str]  # Emergency indicators detected
    disclaimer_added: bool  # Track if medical disclaimer was added
    
    # Final output
    final_response: str  # Synthesized final response
    confidence_score: float  # Confidence in the response (0-1)


# Type hints for better IDE support
IntentType = Literal["symptom", "guidance", "medication", "multi", "emergency"]
UrgencyType = Literal["low", "medium", "high", "emergency"]
AgentType = Literal["symptom_checker", "medical_guidance", "medication_info", "FINISH"]
