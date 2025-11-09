"""
Model configuration dataclass.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for the language model."""
    base_url: str
    api_key: str
    embedding_api_key: str
    embedding_model_name: str
    model_name: str
    temperature: float = 0.0
    max_tokens: int = 2000
    streaming: bool = True
    request_timeout: int = 60
    max_retries: int = 2
    
    def validate(self) -> None:
        """Validate configuration parameters."""
        if not self.api_key:
            raise ValueError("API key is required")
        if not self.base_url:
            raise ValueError("Base URL is required")
        if not self.model_name:
            raise ValueError("Model name is required")
        if not 0 <= self.temperature <= 2:
            raise ValueError("Temperature must be between 0 and 2")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.request_timeout <= 0:
            raise ValueError("request_timeout must be positive")
