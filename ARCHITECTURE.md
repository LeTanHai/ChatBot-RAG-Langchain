# Architecture Diagram

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Streamlit UI (app.py)                   │
│  - User Interface                                               │
│  - Chat History Management                                      │
│  - Error Handling                                               │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      │ uses
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                    AgentService (agent.py)                      │
│  - invoke()                                                     │
│  - invoke_with_details()                                        │
│  - invoke_with_debug()                                          │
└──────────┬──────────────────────────────┬───────────────────────┘
           │                              │
           │ depends on                   │ depends on
           ▼                              ▼
┌──────────────────────────┐    ┌──────────────────────────┐
│   IModelProvider         │    │    ToolManager          │
│   (interfaces.py)        │    │    (tools.py)           │
└──────────┬───────────────┘    └──────────┬───────────────┘
           │                               │
           │ implemented by                │ uses
           ▼                               ▼
┌──────────────────────────┐    ┌──────────────────────────┐
│  OpenAIModelProvider     │    │    ToolRegistry         │
│  (model_provider.py)     │    │    ToolFactory          │
│  - get_model()           │    │    (tools.py)           │
└──────────┬───────────────┘    └──────────┬───────────────┘
           │                               │
           │ uses                          │ creates/manages
           ▼                               ▼
┌──────────────────────────┐    ┌──────────────────────────┐
│    ModelConfig           │    │    BaseTool             │
│    (config.py)           │    │    - DuckDuckGoSearch   │
└──────────┬───────────────┘    │    - Custom Tools       │
           │                    └─────────────────────────┘
           │ loaded from
           ▼
┌──────────────────────────┐
│    AppConfig             │
│    (config.py)           │
│  - from_env()            │
│  - validate()            │
└──────────────────────────┘
```

## Component Interactions

### 1. Application Startup
```
app.py
  ├─> initialize_agent_service()
  │   ├─> AppConfig.from_env()
  │   │   └─> Load .env file
  │   ├─> OpenAIModelProvider(config)
  │   ├─> ToolManager setup
  │   │   ├─> ToolRegistry()
  │   │   ├─> ToolFactory()
  │   │   └─> setup_default_tools()
  │   └─> AgentService(model_provider, tool_manager)
  └─> Cache result for reuse
```

### 2. User Query Flow
```
User Input
  └─> app.py receives query
      └─> agent_service.invoke(query)
          ├─> Get or create agent
          │   ├─> model_provider.get_model()
          │   └─> tool_manager.get_tools()
          ├─> agent.invoke({"messages": HumanMessage})
          │   ├─> LLM processes query
          │   ├─> Calls tools if needed
          │   │   └─> DuckDuckGo search
          │   └─> Generates response
          └─> Return final response
              └─> Display in UI
```

## Dependency Graph

```
┌──────────────┐
│  app.py      │
└──────┬───────┘
       │
       ├─────────────────────────────────┐
       │                                 │
       ▼                                 ▼
┌──────────────┐              ┌──────────────────┐
│  agent.py    │              │  config.py       │
└──────┬───────┘              └──────────────────┘
       │                                 ▲
       ├─────────┬───────────┐          │
       │         │           │          │
       ▼         ▼           ▼          │
┌─────────┐ ┌────────┐ ┌──────────┐    │
│interfaces│ │tools.py│ │model_    │────┘
│.py      │ └────────┘ │provider  │
└─────────┘            │.py       │
                       └──────────┘
```

## SOLID Principles Mapping

### Single Responsibility Principle (SRP)
- **config.py**: Configuration management only
- **model_provider.py**: Model creation only  
- **tools.py**: Tool management only
- **agent.py**: Agent orchestration only
- **app.py**: UI and user interaction only

### Open-Closed Principle (OCP)
- **ToolFactory**: Add new tools by extending, not modifying
- **ToolRegistry**: Register new tools without changing existing code

### Liskov Substitution Principle (LSP)
- Any implementation of `IModelProvider` can replace `OpenAIModelProvider`
- Any implementation of `IAgentService` can replace `AgentService`

### Interface Segregation Principle (ISP)
- **IToolProvider**: Only tool-related methods
- **IModelProvider**: Only model-related methods
- **IAgentService**: Only agent invocation methods

### Dependency Inversion Principle (DIP)
- **AgentService** depends on abstractions (`IModelProvider`, not concrete classes)
- High-level modules never depend on low-level implementation details
- All dependencies injected through constructors

## Extension Points

### Adding a New Tool
```python
# 1. Create tool class
class MyTool(BaseTool):
    name = "my_tool"
    description = "My custom tool"
    
    def _run(self, query: str) -> str:
        return "result"

# 2. Add factory method (optional)
class ToolFactory:
    @staticmethod
    def create_my_tool() -> BaseTool:
        return MyTool()

# 3. Register and use
tool_manager.add_custom_tool(MyTool())
```

### Adding a New Model Provider
```python
# 1. Implement interface
class AzureModelProvider(IModelProvider):
    def __init__(self, config: ModelConfig):
        self._config = config
    
    def get_model(self) -> Any:
        # Azure OpenAI implementation
        pass

# 2. Use in agent
model_provider = AzureModelProvider(config)
agent_service = AgentService(model_provider, tool_manager)
```

### Adding a New Configuration Source
```python
# 1. Extend AppConfig
@dataclass(frozen=True)
class AppConfig:
    @classmethod
    def from_yaml(cls, path: str) -> "AppConfig":
        # Load from YAML file
        pass
    
    @classmethod
    def from_dict(cls, data: dict) -> "AppConfig":
        # Load from dictionary
        pass
```
