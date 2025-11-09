"""
OpenAI model provider implementation.
"""
from typing import Any
from langchain_openai import ChatOpenAI
from src.config import ModelConfig
from src.core import IModelProvider


class OpenAIModelProvider(IModelProvider):
    """Provider for OpenAI-compatible language models."""
    
    def __init__(self, config: ModelConfig):
        self._config = config
        self._model = None
    
    def get_model(self) -> Any:
        """Get or create the language model instance."""
        if self._model is None:
            self._model = self._create_model()
        return self._model
    
    # Create llm model with optimizations
    def _create_model(self) -> ChatOpenAI:
        """Create a new ChatOpenAI instance with performance optimizations."""
        return ChatOpenAI(
            base_url=self._config.base_url,
            api_key=self._config.api_key,
            model=self._config.model_name,
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
            streaming=self._config.streaming,
            request_timeout=self._config.request_timeout,
            max_retries=self._config.max_retries
        )
