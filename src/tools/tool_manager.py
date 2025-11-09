"""
Tool manager for managing tool lifecycle.
"""
from typing import List
from langchain_core.tools import BaseTool
from .tool_registry import ToolRegistry
from .tool_factory import ToolFactory


class ToolManager:
    """
    Manages tool lifecycle and provides tools to agents.
    Follows Single Responsibility Principle - only handles tool management.
    """
    
    def __init__(self, registry: ToolRegistry, factory: ToolFactory):
        self._registry = registry
        self._factory = factory
    
    def setup_default_tools(self) -> None:
        """Setup default tools for the agent."""
        search_tool = self._factory.create_search_tool()
        self._registry.register(search_tool)
        
        datetime_tool = self._factory.create_datetime_tool()
        self._registry.register(datetime_tool)
    
    def get_tools(self) -> List[BaseTool]:
        """Get all available tools."""
        return self._registry.get_all()
    
    def add_custom_tool(self, tool: BaseTool) -> None:
        """Add a custom tool to the registry."""
        self._registry.register(tool)
