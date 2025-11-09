"""
Multi-Agent Healthcare Service with LangGraph Orchestration.
Replaces the simple agent with a supervisor-based multi-agent system.
"""
from typing import Any, List, Dict, Optional
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage

from src.core import IAgentService, IModelProvider
from src.rag.retriever import MedicalRetriever
from src.graph.workflow_builder import HealthcareWorkflowBuilder


class MultiAgentHealthcareService(IAgentService):
    """
    Healthcare service using LangGraph multi-agent orchestration.
    Implements supervisor pattern with specialized medical agents.
    """
    
    def __init__(
        self, 
        model_provider: IModelProvider,
        rag_retriever: Optional[MedicalRetriever] = None
    ):
        """
        Initialize multi-agent healthcare service.
        
        Args:
            model_provider: Provider for language model
            rag_retriever: Optional RAG retriever for medical knowledge
        """
        self._model_provider = model_provider
        self._rag_retriever = rag_retriever
        self._workflow = None
        self._conversation_history: List[BaseMessage] = []
        
    def _get_workflow(self):
        """Lazy initialization of LangGraph workflow."""
        if self._workflow is None:
            model = self._model_provider.get_model()
            builder = HealthcareWorkflowBuilder(model, self._rag_retriever)
            self._workflow = builder.build_workflow()
            self._workflow_builder = builder
        return self._workflow
    
    def invoke(self, prompt: str, use_history: bool = True) -> str:
        """
        Invoke the multi-agent workflow with a prompt.
        
        Args:
            prompt: User's medical query
            use_history: Whether to include conversation history
            
        Returns:
            Final synthesized response
        """
        workflow = self._get_workflow()
        
        # Create initial state
        initial_state = self._workflow_builder.create_initial_state(prompt)
        
        # Add conversation history if requested
        if use_history and self._conversation_history:
            initial_state["messages"] = self._conversation_history[-6:]
        
        # Execute workflow
        result = workflow.invoke(initial_state)
        
        # Extract final response
        final_response = result.get("final_response", "I apologize, but I couldn't generate a response. Please try again.")
        
        # Update conversation history
        if use_history:
            self._conversation_history.append(HumanMessage(content=prompt))
            self._conversation_history.append(AIMessage(content=final_response))
            
            # Keep only recent history
            if len(self._conversation_history) > 20:
                self._conversation_history = self._conversation_history[-20:]
        
        return final_response
    
    def stream(self, prompt: str, use_history: bool = True):
        """
        Stream the multi-agent workflow response.
        
        Note: LangGraph workflows are executed step-by-step, so we yield
        intermediate progress and then the final response.
        
        Args:
            prompt: User's medical query
            use_history: Whether to include conversation history
            
        Yields:
            Progress updates and final response
        """
        workflow = self._get_workflow()
        
        # Create initial state
        initial_state = self._workflow_builder.create_initial_state(prompt)
        
        # Add conversation history if requested
        if use_history and self._conversation_history:
            initial_state["messages"] = self._conversation_history[-6:]
        
        # Stream workflow execution
        final_response = ""
        for step_output in workflow.stream(initial_state):
            # Each step_output is a dict with node name as key
            node_name = list(step_output.keys())[0]
            node_result = step_output[node_name]
            
            # Check if we have a final response
            if "final_response" in node_result and node_result["final_response"]:
                final_response = node_result["final_response"]
                
                # Check for "Final Answer:" marker and extract only that part
                if "Final Answer:" in final_response:
                    final_response = final_response.split("Final Answer:")[-1].strip()
                
                yield final_response
        
        # If no final response was generated, provide fallback
        if not final_response:
            final_response = "I apologize, but I couldn't generate a response. Please try again."
            yield final_response
        
        # Update conversation history
        if use_history:
            self._conversation_history.append(HumanMessage(content=prompt))
            self._conversation_history.append(AIMessage(content=final_response))
            
            # Keep only recent history
            if len(self._conversation_history) > 20:
                self._conversation_history = self._conversation_history[-20:]
    
    def invoke_with_details(self, prompt: str, use_history: bool = True) -> dict:
        """
        Invoke workflow and return detailed information about execution.
        
        Args:
            prompt: User's medical query
            use_history: Whether to include conversation history
            
        Returns:
            Dictionary with detailed execution information
        """
        workflow = self._get_workflow()
        
        # Create initial state
        initial_state = self._workflow_builder.create_initial_state(prompt)
        
        # Add conversation history if requested
        if use_history and self._conversation_history:
            initial_state["messages"] = self._conversation_history[-6:]
        
        # Execute workflow
        result = workflow.invoke(initial_state)
        
        # Extract information
        final_response = result.get("final_response", "")
        
        # Update conversation history
        if use_history:
            self._conversation_history.append(HumanMessage(content=prompt))
            if final_response:
                self._conversation_history.append(AIMessage(content=final_response))
        
        return {
            "messages": [HumanMessage(content=prompt), AIMessage(content=final_response)],
            "final_response": final_response,
            "conversation_length": len(self._conversation_history),
            "workflow_path": result.get("workflow_path", []),
            "agent_responses": result.get("agent_responses", {}),
            "urgency_level": result.get("urgency_level", "unknown"),
            "red_flags": result.get("red_flags", []),
            "confidence_score": result.get("confidence_score", 0.0)
        }
    
    def get_conversation_history(self) -> List[BaseMessage]:
        """Get conversation history."""
        return self._conversation_history.copy()
    
    def clear_conversation_history(self) -> None:
        """Clear conversation history."""
        self._conversation_history.clear()
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        """Get conversation summary statistics."""
        user_messages = [msg for msg in self._conversation_history if isinstance(msg, HumanMessage)]
        ai_messages = [msg for msg in self._conversation_history if isinstance(msg, AIMessage)]
        
        return {
            "total_messages": len(self._conversation_history),
            "user_messages": len(user_messages),
            "ai_messages": len(ai_messages),
            "conversation_turns": len(user_messages)
        }
