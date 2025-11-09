"""
Tool registry for managing available tools.
"""
from typing import List
from langchain_core.tools import BaseTool


class ToolRegistry:
    """Registry for managing available tools."""
    
    def __init__(self):
        self._tools: List[BaseTool] = []
    
    def register(self, tool: BaseTool) -> None:
        """Register a new tool."""
        if tool not in self._tools:
            self._tools.append(tool)
    
    def get_all(self) -> List[BaseTool]:
        """Get all registered tools."""
        return self._tools.copy()
    
    def clear(self) -> None:
        """Clear all registered tools."""
        self._tools.clear()
