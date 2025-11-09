"""
LangGraph workflow builder for multi-agent healthcare system.
Implements supervisor pattern with specialized medical agents.
"""
from langgraph.graph import StateGraph, END
from langchain_core.language_models import BaseChatModel
from typing import Optional

from src.graph.state import HealthcareState
from src.graph.nodes.workflow_nodes import (
    supervisor_router_node,
    symptom_checker_node,
    medical_guidance_node,
    medication_info_node,
    parallel_agents_node,
    synthesis_node,
    should_continue
)
from src.healthcare.agents.supervisor_agent import SupervisorAgent
from src.healthcare.agents.symptom_checker_agent import SymptomCheckerAgent
from src.healthcare.agents.medical_guidance_agent import MedicalGuidanceAgent
from src.healthcare.agents.medication_info_agent import MedicationInfoAgent
from src.healthcare.triage import MedicalTriageSystem


class HealthcareWorkflowBuilder:
    """
    Builder for LangGraph healthcare workflow with supervisor pattern.
    Creates a stateful workflow orchestrating multiple specialized agents.
    """
    
    def __init__(
        self,
        model: BaseChatModel,
        rag_retriever: Optional[object] = None
    ):
        """
        Initialize workflow builder.
        
        Args:
            model: Language model for all agents
            rag_retriever: Optional RAG retriever for medical knowledge
        """
        self.model = model
        self.rag_retriever = rag_retriever
        
        # Initialize components
        self.triage_system = MedicalTriageSystem()
        
        # Initialize agents
        self.supervisor = SupervisorAgent(model, self.triage_system)
        self.symptom_checker = SymptomCheckerAgent(model, rag_retriever)
        self.medical_guidance = MedicalGuidanceAgent(model, rag_retriever)
        self.medication_info = MedicationInfoAgent(model, rag_retriever)
    
    def build_workflow(self) -> StateGraph:
        """
        Build the LangGraph workflow with supervisor and specialized agents.
        
        Returns:
            Compiled StateGraph ready for execution
        """
        # Create workflow graph
        workflow = StateGraph(HealthcareState)
        
        # Add nodes
        workflow.add_node(
            "supervisor",
            lambda state: supervisor_router_node(state, self.supervisor)
        )
        workflow.add_node(
            "symptom_checker",
            lambda state: symptom_checker_node(state, self.symptom_checker)
        )
        workflow.add_node(
            "medical_guidance",
            lambda state: medical_guidance_node(state, self.medical_guidance)
        )
        workflow.add_node(
            "medication_info",
            lambda state: medication_info_node(state, self.medication_info)
        )
        workflow.add_node(
            "parallel",
            lambda state: parallel_agents_node(
                state,
                self.symptom_checker,
                self.medical_guidance,
                self.medication_info
            )
        )
        workflow.add_node(
            "synthesis",
            lambda state: synthesis_node(state, self.supervisor)
        )
        
        # Set entry point
        workflow.set_entry_point("supervisor")
        
        # Add conditional edges from supervisor to specialized agents or parallel execution
        workflow.add_conditional_edges(
            "supervisor",
            should_continue,
            {
                "symptom_checker": "symptom_checker",
                "medical_guidance": "medical_guidance",
                "medication_info": "medication_info",
                "parallel": "parallel",
                "synthesis": "synthesis"
            }
        )
        
        # Add edges from specialized agents to synthesis
        workflow.add_conditional_edges(
            "symptom_checker",
            should_continue,
            {
                "symptom_checker": "symptom_checker",
                "medical_guidance": "medical_guidance",
                "medication_info": "medication_info",
                "synthesis": "synthesis"
            }
        )
        
        workflow.add_conditional_edges(
            "medical_guidance",
            should_continue,
            {
                "symptom_checker": "symptom_checker",
                "medical_guidance": "medical_guidance",
                "medication_info": "medication_info",
                "synthesis": "synthesis"
            }
        )
        
        workflow.add_conditional_edges(
            "medication_info",
            should_continue,
            {
                "symptom_checker": "symptom_checker",
                "medical_guidance": "medical_guidance",
                "medication_info": "medication_info",
                "synthesis": "synthesis"
            }
        )
        
        # Parallel execution goes directly to synthesis
        workflow.add_edge("parallel", "synthesis")
        
        # Synthesis always ends
        workflow.add_edge("synthesis", END)
        
        # Compile workflow
        return workflow.compile()
    
    def create_initial_state(self, query: str) -> HealthcareState:
        """
        Create initial state for workflow execution.
        
        Args:
            query: User's medical query
            
        Returns:
            Initial HealthcareState
        """
        return {
            "messages": [],
            "query": query,
            "intent": "multi",
            "urgency_level": "low",
            "next_agent": "",
            "remaining_agents": [],
            "execute_parallel": False,
            "agent_responses": {},
            "workflow_path": [],
            "documents": [],
            "document_sources": [],
            "red_flags": [],
            "disclaimer_added": False,
            "final_response": "",
            "confidence_score": 0.0
        }
