"""
Factory for creating tool instances.
"""
from langchain_core.tools import BaseTool
from langchain_community.tools import DuckDuckGoSearchResults
from src.tools.datetime_tool import DateTimeTool


class ToolFactory:
    """Factory for creating tool instances."""
    
    @staticmethod
    def create_search_tool() -> BaseTool:
        """Create DuckDuckGo search tool."""
        return DuckDuckGoSearchResults()
    
    @staticmethod
    def create_datetime_tool() -> BaseTool:
        """Create DateTime tool for getting current date and time."""
        return DateTimeTool()
    
    # Easy to extend with more tool creation methods
    # @staticmethod
    # def create_calculator_tool() -> BaseTool:
    #     """Create calculator tool."""
    #     return CalculatorTool()
