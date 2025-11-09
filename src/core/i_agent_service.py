"""
Agent service interface.
"""
from abc import ABC, abstractmethod


class IAgentService(ABC):
    """Abstract interface for agent services."""
    
    @abstractmethod
    def invoke(self, prompt: str) -> str:
        """
        Invoke the agent with a prompt.
        
        Args:
            prompt: The user's input prompt
            
        Returns:
            The agent's response as a string
        """
        pass
    
    @abstractmethod
    def invoke_with_details(self, prompt: str) -> dict:
        """
        Invoke the agent and return detailed response.
        
        Args:
            prompt: The user's input prompt
            
        Returns:
            Dictionary containing messages and metadata
        """
        pass
