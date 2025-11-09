# AI Agent - Refactored Architecture

This project implements an AI agent with a clean, maintainable architecture following SOLID principles.

## Architecture Overview

The codebase has been refactored to follow SOLID principles and best practices:

### SOLID Principles Applied

1. **Single Responsibility Principle (SRP)**
   - `config.py`: Handles only configuration management
   - `model_provider.py`: Responsible only for model creation
   - `tools.py`: Manages tool lifecycle and registration
   - `agent.py`: Orchestrates agent operations
   - `app.py`: Manages UI and user interactions

2. **Open-Closed Principle (OCP)**
   - `ToolFactory` allows easy addition of new tools without modifying existing code
   - `ToolRegistry` enables extension through registration, not modification

3. **Liskov Substitution Principle (LSP)**
   - Abstract base classes (`IModelProvider`, `IAgentService`) can be substituted with any concrete implementation

4. **Interface Segregation Principle (ISP)**
   - Focused interfaces (`IToolProvider`, `IModelProvider`, `IAgentService`) for specific responsibilities

5. **Dependency Inversion Principle (DIP)**
   - High-level modules depend on abstractions (interfaces), not concrete implementations
   - Dependency injection used throughout

## Project Structure

```
├── src/                           # Main source package
│   ├── config/                    # Configuration management
│   │   ├── __init__.py
│   │   ├── model_config.py       # Model configuration
│   │   └── app_config.py         # Application configuration
│   ├── core/                      # Core interfaces (SOLID principles)
│   │   ├── __init__.py
│   │   ├── i_tool_provider.py    # Tool provider interface
│   │   ├── i_model_provider.py   # Model provider interface
│   │   └── i_agent_service.py    # Agent service interface
│   ├── providers/                 # Implementation providers
│   │   ├── __init__.py
│   │   └── openai_model_provider.py  # OpenAI model provider
│   ├── services/                  # Business logic services
│   │   ├── __init__.py
│   │   └── agent_service.py      # Main agent service
│   ├── tools/                     # Tool management system
│   │   ├── __init__.py
│   │   ├── tool_registry.py      # Tool registry
│   │   ├── tool_factory.py       # Tool factory
│   │   └── tool_manager.py       # Tool manager
│   └── ui/                        # User interface
│       ├── __init__.py
│       └── streamlit_app.py      # Streamlit application
├── app.py                         # Application entry point
├── requirements.txt               # Python dependencies
├── .env.example                   # Environment variables template
└── .gitignore                     # Git ignore rules
```

## Module Descriptions

### `config.py`
- **Purpose**: Centralized configuration management
- **Key Classes**:
  - `ModelConfig`: Immutable dataclass for model settings
  - `AppConfig`: Main application configuration with validation
- **Features**: Environment variable loading, validation, type safety

### `interfaces.py`
- **Purpose**: Define contracts for dependency inversion
- **Key Interfaces**:
  - `IToolProvider`: Protocol for tool providers
  - `IModelProvider`: Abstract base for model providers
  - `IAgentService`: Abstract base for agent services
- **Benefits**: Enables testing, swappable implementations, clear contracts

### `model_provider.py`
- **Purpose**: Encapsulate model creation logic
- **Key Classes**:
  - `OpenAIModelProvider`: Implements `IModelProvider` for OpenAI-compatible models
- **Features**: Lazy initialization, configuration-based setup

### `tools.py`
- **Purpose**: Manage tool lifecycle and registration
- **Key Classes**:
  - `ToolRegistry`: Central registry for tools
  - `ToolFactory`: Factory for creating tool instances
  - `ToolManager`: High-level tool management
- **Benefits**: Easy to add new tools, centralized management, testable

### `agent.py`
- **Purpose**: Core agent functionality with dependency injection and conversation memory
- **Key Classes**:
  - `AgentService`: Main agent implementation with memory management
- **Methods**:
  - `invoke()`: Simple invocation returning final response (with optional memory)
  - `invoke_with_details()`: Detailed response with messages and history
  - `invoke_with_debug()`: Debug mode with console output
  - `get_conversation_history()`: Retrieve full conversation history
  - `clear_conversation_history()`: Clear conversation memory
  - `get_conversation_summary()`: Get conversation statistics
- **Benefits**: Testable, flexible, maintainable, context-aware

### `app.py`
- **Purpose**: Streamlit web interface
- **Features**:
  - Chat history management with persistent memory
  - Conversation statistics display
  - Memory toggle (enable/disable context retention)
  - Cached agent service initialization
  - Error handling
  - Clean, user-friendly UI with emoji indicators

## Setup and Installation

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Create `.env` file**:
   ```env
   OPENAI_API_KEY=your_api_key_here
   BASE_URL=https://aiportalapi.stu-platform.live/jpe
   MODEL_NAME=gpt-4.1-mini
   TEMPERATURE=0
   DEBUG=false
   ```

3. **Run the application**:
   ```bash
   streamlit run app.py
   ```

## Usage Examples

### Using the Agent Service Directly

**Option 1: Using new modular structure (Recommended)**
### Using the Agent Service Directly

```python
from src.config import AppConfig
from src.providers import OpenAIModelProvider
from src.tools import ToolRegistry, ToolFactory, ToolManager
from src.services import AgentService

# Setup
config = AppConfig.from_env()
model_provider = OpenAIModelProvider(config.model_config)

tool_registry = ToolRegistry()
tool_factory = ToolFactory()
tool_manager = ToolManager(tool_registry, tool_factory)
# Create agent
agent_service = AgentService(model_provider, tool_manager)

# Simple invocation with memory (default)
response = agent_service.invoke("What's the weather in Tokyo?")
print(response)

# Continue conversation - agent remembers previous context
follow_up = agent_service.invoke("What about tomorrow?")
print(follow_up)

# Invoke without memory
response_no_memory = agent_service.invoke("New topic", use_history=False)

# Detailed invocation
details = agent_service.invoke_with_details("What's the weather in Tokyo?")
print(f"Messages: {details['messages']}")
print(f"Final Response: {details['final_response']}")
print(f"Conversation Length: {details['conversation_length']}")

# Get conversation statistics
summary = agent_service.get_conversation_summary()
print(f"Total turns: {summary['conversation_turns']}")
print(f"Total messages: {summary['total_messages']}")

# Clear history when needed
agent_service.clear_conversation_history()he weather in Tokyo?")
print(f"Messages: {details['messages']}")
print(f"Final Response: {details['final_response']}")
```
```python
from langchain_core.tools import BaseTool

# Create your custom tool
class MyCustomTool(BaseTool):
    name = "my_custom_tool"
    description = "Does something custom"
    
    def _run(self, query: str) -> str:
        # Your implementation
        return "result"

# Add to tool manager
custom_tool = MyCustomTool()
tool_manager.add_custom_tool(custom_tool)
```

## Benefits of This Architecture

1. **Testability**: Each component can be tested in isolation
2. **Maintainability**: Changes are localized to specific modules
3. **Extensibility**: Easy to add new tools, models, or features
4. **Type Safety**: Strong typing with dataclasses and protocols
5. **Configuration Management**: Centralized, validated configuration
6. **Dependency Injection**: Loose coupling between components
7. **Error Handling**: Proper validation and error messages
8. **Documentation**: Clear interfaces and well-documented code

## Testing Strategy

The architecture supports multiple testing approaches:

1. **Unit Tests**: Test individual components with mocked dependencies
2. **Integration Tests**: Test component interactions
3. **Mock Implementations**: Easy to create mock providers for testing
## Conversation Memory Features

The agent now includes comprehensive conversation memory capabilities:

### Memory Management
- **Automatic Context**: Agent remembers previous messages in the conversation
- **Toggle Control**: Enable/disable memory per invocation
- **History Access**: Retrieve full conversation history programmatically
- **Clear Function**: Reset conversation history when needed

### Conversation Analysis
- **Turn Tracking**: Count conversation turns (user questions)
- **Message Counting**: Track total messages (user + AI responses)
- **Statistics**: Real-time conversation metrics in the UI

### How It Works
1. User sends a message
2. Agent retrieves conversation history
3. Combines history + new message
4. LangChain agent processes with full context
5. Response is stored in history
6. Next message has access to previous context

### Benefits
- **Context-Aware Responses**: "What about tomorrow?" references previous weather query
- **Follow-up Questions**: Natural conversation flow
- **Reference Previous Topics**: "Tell me more about that" works correctly
- **Flexible Control**: Enable/disable per use case

## Future Enhancements

- Add logging system
- Implement metrics and monitoring
- Add more tool types (calculator, database, APIs)
- Create comprehensive test suite
- Add async support for better performance
- Implement caching layer
- Add conversation summarization for long chats
- Export conversation history to file
    mock_tool_manager = Mock()
    
    # Create agent with mocks
    agent = AgentService(mock_model_provider, mock_tool_manager)
    
    # Test behavior
    # ...
```

## Future Enhancements

- Add logging system
- Implement metrics and monitoring
- Add more tool types (calculator, database, APIs)
- Create comprehensive test suite
- Add async support for better performance
- Implement caching layer
- Add conversation memory management

## License

[Your License Here]
