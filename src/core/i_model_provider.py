"""
Model provider interface.
"""
from abc import ABC, abstractmethod
from typing import Any


class IModelProvider(ABC):
    """Abstract interface for language model providers."""
    
    @abstractmethod
    def get_model(self) -> Any:
        """Get the language model instance."""
        pass
