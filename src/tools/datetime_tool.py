"""
DateTime tool for providing current date and time information.
"""
from datetime import datetime
from langchain_core.tools import BaseTool
from typing import Optional


class DateTimeTool(BaseTool):
    """Tool that provides current date and time information."""
    
    name: str = "get_current_datetime"
    description: str = (
        "Get the current date and time. "
        "Use this when you need to know what day it is, what time it is, "
        "or to answer questions about the current date or time. "
        "Returns the current date, day of week, and time."
    )
    
    def _run(self, query: Optional[str] = None) -> str:
        """
        Get current date and time information.
        
        Args:
            query: Optional query parameter (not used, for compatibility)
            
        Returns:
            Formatted string with current date and time
        """
        now = datetime.now()
        
        # Format the response
        day_name = now.strftime("%A")
        date_str = now.strftime("%B %d, %Y")
        time_str = now.strftime("%I:%M %p")
        
        return (
            f"Current Date: {day_name}, {date_str}\n"
            f"Current Time: {time_str}\n"
            f"Timezone: Local time"
        )
    
    async def _arun(self, query: Optional[str] = None) -> str:
        """Async version of _run."""
        return self._run(query)
