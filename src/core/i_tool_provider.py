"""
Tool provider interface.
"""
from typing import List, Protocol
from langchain_core.tools import BaseTool


class IToolProvider(Protocol):
    """Interface for tool providers."""
    
    def get_tools(self) -> List[BaseTool]:
        """Get list of tools."""
        ...
