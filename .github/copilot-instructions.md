# AI Agent Codebase Instructions

## Architecture Overview

This is a **SOLID-principled AI agent chatbot** with streaming responses, conversation memory, and tool integration. Built with LangChain + Streamlit.

**Key Pattern**: Dependency Injection everywhere. `AgentService` depends on abstractions (`IModelProvider`, `IAgentService`), not concrete classes.

```
Streamlit UI → AgentService → [IModelProvider + ToolManager] → LangChain Agent → OpenAI API
```

## Critical Knowledge

### 1. Three-Layer Dependency Flow

**Interfaces (src/core/)** → **Implementations (src/providers/, src/services/)** → **UI (src/ui/)**

- `IModelProvider`: Contract for model creation (implemented by `OpenAIModelProvider`)
- `IAgentService`: Contract for agent operations (implemented by `AgentService`)
- `ToolManager`: Orchestrates `ToolRegistry` + `ToolFactory` for tool lifecycle

### 2. Agent Invocation Modes

`AgentService` has **three invocation patterns**:

```python
# 1. Simple: Just get the response (most common in UI)
response = agent_service.invoke("query", use_history=True)

# 2. Detailed: Get messages + metadata
details = agent_service.invoke_with_details("query")

# 3. Streaming: Token-by-token with stream_mode="messages"
for chunk in agent_service.stream("query"):
    yield chunk  # Accumulated text, not deltas
```

**IMPORTANT**: `stream()` uses `stream_mode="messages"` and yields **accumulated text**, not token deltas. Streamlit UI should display `full_response + "▌"` cursor.

### 3. Conversation Memory System

- Stored in `AgentService._conversation_history: List[BaseMessage]`
- Limited to **last 20 messages** to prevent context overflow (see line 69, 131 in `agent_service.py`)
- Toggle with `use_history` parameter in any invoke method
- Clear with `agent_service.clear_conversation_history()`

**Pattern**: User message → append to history → invoke with full history → append AI response → return

### 4. Streaming Implementation Details

**Key Pattern** (src/services/agent_service.py:73-107):
```python
for token, metadata in agent.stream({"messages": messages}, stream_mode="messages"):
    # Skip ToolMessages (has tool_call_id)
    if hasattr(token, 'tool_call_id'):
        continue
    # Skip AIMessages with tool_calls (agent deciding to use tool)
    if hasattr(token, 'tool_calls') and token.tool_calls:
        continue
    # Only yield AI response content
    if hasattr(token, 'content') and token.content:
        full_response += token.content
        yield full_response
```

**WHY**: `stream_mode="messages"` streams all messages including tool calls/outputs. We filter to show only final AI responses.

### 5. Tool System Architecture

**Three-component pattern**:
- `ToolRegistry`: Stores tools by name
- `ToolFactory`: Creates tool instances (static methods like `create_search_tool()`)
- `ToolManager`: High-level API orchestrating registry + factory

**Adding a new tool**:
1. Create in `ToolFactory` as static method returning `BaseTool`
2. Register in `ToolManager.setup_default_tools()`
3. Tool automatically available to agent via `tool_manager.get_tools()`

## Development Workflows

### Running the App

```bash
# Always use venv Python
source .venv/bin/activate
streamlit run app.py

# OR use venv directly
.venv/bin/streamlit run app.py
```

### Required Environment Variables

Create `.env` from `.env.example`:
```env
OPENAI_API_KEY=sk-...
BASE_URL=https://aiportalapi.stu-platform.live/jpe  # Custom OpenAI-compatible endpoint
MODEL_NAME=gpt-4.1-mini
TEMPERATURE=0
```

**IMPORTANT**: This uses a **custom OpenAI-compatible API endpoint** via `BASE_URL`.

### Adding Debug Output

Use `print()` statements - they show in Streamlit terminal (not browser). Example pattern:
```python
print(f"🚀 [INVOKE] Starting at {time.strftime('%H:%M:%S')}")
# ... operation
print(f"✅ [INVOKE] Completed in {duration:.2f} seconds")
```

See `agent_service.py` lines 80-84 for streaming debug pattern.

## Project-Specific Conventions

### 1. Immutable Configuration

**Pattern**: Use `@dataclass(frozen=True)` for all config classes (see `src/config/model_config.py`)

```python
@dataclass(frozen=True)
class ModelConfig:
    model_name: str = "gpt-4.1-mini"
    temperature: float = 0.0
    max_tokens: int = 2000
    streaming: bool = True
```

### 2. Lazy Agent Initialization

`AgentService._get_agent()` creates agent only on first use. **WHY**: Streamlit caches `AgentService` instance, but agent should only initialize when needed.

### 3. Streamlit State Management

**Pattern**: Always use `st.session_state` for persistence across reruns:
```python
if "messages" not in st.session_state:
    st.session_state.messages = []
```

**Critical**: After streaming completes, call `st.rerun()` to update sidebar stats (see `streamlit_app.py` line 162).

### 4. Error Handling in UI

Always wrap agent calls in try-except and append errors to chat:
```python
try:
    response = agent_service.stream(query)
except Exception as e:
    st.session_state.messages.append({"role": "assistant", "content": f"❌ Error: {str(e)}"})
    st.rerun()
```

## Integration Points

### LangChain Agent Creation

Uses `langchain.agents.create_agent()` (not `initialize_agent` or other patterns). Requires:
- `model`: ChatOpenAI instance with streaming enabled
- `tools`: List of `BaseTool` instances

**Location**: `agent_service.py:29-31`

### Streamlit Caching

`@st.cache_resource` on `initialize_agent_service()` ensures **singleton** across reruns. **WHY**: Preserve conversation memory and avoid re-initialization.

### DuckDuckGo Search Tool

Default tool from `langchain_community.tools.DuckDuckGoSearchResults`. Created in `ToolFactory.create_search_tool()`.

**Note**: Requires `duckduckgo-search` package (not standard langchain).

## Common Pitfalls

1. **Don't filter tokens by `hasattr(token, 'name')`** - Too broad, blocks all messages. Use `tool_call_id` check instead.

2. **Stream yields accumulated text, not deltas** - UI must handle: `previous = "Hello"`, next chunk = `"Hello world"`, delta = `" world"`.

3. **Conversation history grows unbounded** - Always limit to last N messages (currently 20).

4. **Streamlit reruns lose state** - Use `st.session_state` for anything that must persist.

5. **Tool execution blocks streaming** - Agent must complete tool calls before streaming final response. Show "🤔 Thinking..." indicator.

## File Structure Quick Reference

- `src/core/`: Abstract interfaces (read these first to understand contracts)
- `src/config/`: Dataclass configs loaded from `.env`
- `src/providers/`: Concrete implementations of core interfaces
- `src/services/agent_service.py`: **Most important file** - all agent logic
- `src/tools/`: Tool management (registry pattern)
- `src/ui/streamlit_app.py`: **UI logic** - study for Streamlit patterns
- `app.py`: Entry point (just imports and runs `main()`)

## Testing Strategy

**Current**: No formal tests. Debug via:
1. Print statements in agent_service (visible in terminal)
2. Streamlit's live reload for UI changes
3. `invoke_with_debug()` for detailed message inspection

**To add tests**: Mock `IModelProvider` and `ToolManager`, test `AgentService` methods in isolation.
