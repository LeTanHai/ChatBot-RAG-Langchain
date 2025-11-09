"""
Agent service implementation with dependency injection and RAG integration.
"""
import time
from typing import Any, List, Dict, Optional
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, SystemMessage
from langchain import hub
from langchain.agents import create_react_agent, AgentExecutor

from src.core import IAgentService, IModelProvider
from src.tools import ToolManager
from src.rag.retriever import MedicalRetriever
from src.services.prompt_manager import PromptManager


class AgentService(IAgentService):
    """
    Main agent service implementation with conversation memory and RAG.
    Follows Dependency Inversion Principle - depends on abstractions, not concretions.
    
    RAG retriever is injected as optional dependency, initialized at startup.
    """
    
    def __init__(
        self, 
        model_provider: IModelProvider, 
        tool_manager: ToolManager,
        rag_retriever: Optional[MedicalRetriever] = None
    ):
        self._model_provider = model_provider
        self._tool_manager = tool_manager
        self._agent = None
        self._conversation_history: List[BaseMessage] = []
        self._rag_retriever = rag_retriever
        self._prompt_manager = PromptManager()
    
    def _get_rag_context(self, query: str) -> str:
        """Retrieve and format relevant context from RAG system."""
        if not self._rag_retriever:
            return ""
        
        try:
            # Retrieve relevant chunks
            results = self._rag_retriever.retrieve_medical_info(query=query, top_k=3)
            
            # Get raw results for formatting
            if 'results' in results and results['results']:
                formatted_context = self._prompt_manager.format_rag_context(results['results'])
                return formatted_context
            
            # Fallback to context string if available
            context = results.get('context', '')
            return context if context else ""
            
        except Exception as e:
            print(f"⚠️ RAG retrieval error: {e}")
            return ""
    
    def _get_agent(self) -> Any:
        """Lazy initialization of the agent."""
        if self._agent is None:
            model = self._model_provider.get_model()
            tools = self._tool_manager.get_tools()
            # Create react agent with prompt
            prompt = hub.pull("hwchase17/react")
            agent = create_react_agent(model, tools, prompt)
            # Wrap in AgentExecutor for execution with streaming callbacks
            self._agent = AgentExecutor(
                agent=agent, 
                tools=tools, 
                verbose=False,
                return_intermediate_steps=False,
                handle_parsing_errors=True
            )
        return self._agent
    
    def invoke(self, prompt: str, use_history: bool = True) -> str:
        """
        Invoke the agent with a prompt and return the final response.
        
        Args:
            prompt: The user's input prompt
            use_history: Whether to include conversation history
            
        Returns:
            The agent's final response as a string
        """
        response = self.invoke_with_debug(prompt, use_history)
        return response["final_response"]
    
    async def _astream_response(self, agent, enhanced_prompt):
        """Async helper to stream only the Final Answer from agent."""
        full_response = ""
        collecting_final_answer = False
        
        async for event in agent.astream_events({"input": enhanced_prompt}, version="v1"):
            kind = event["event"]
            
            # Only stream LLM tokens
            if kind == "on_chat_model_stream":
                content = event["data"]["chunk"].content
                if content:
                    full_response += content
                    
                    # Check if we hit "Final Answer:" marker
                    if "Final Answer:" in full_response and not collecting_final_answer:
                        collecting_final_answer = True
                        # Extract only text after "Final Answer:"
                        final_answer_text = full_response.split("Final Answer:")[-1].strip()
                        yield final_answer_text
                    elif collecting_final_answer:
                        # Continue streaming only the final answer part
                        final_answer_text = full_response.split("Final Answer:")[-1].strip()
                        yield final_answer_text
        
        # If no "Final Answer:" marker found, return the full response
        if not collecting_final_answer and full_response:
            yield full_response
    
    def stream(self, prompt: str, use_history: bool = True):
        """
        Stream the agent response with token-by-token streaming from LLM.
        
        Args:
            prompt: The user's input prompt
            use_history: Whether to include conversation history
            
        Yields:
            Accumulated response text as tokens arrive
        """
        agent = self._get_agent()
        
        # Add RAG context if retriever is available
        enhanced_prompt = prompt
        if self._rag_retriever:
            rag_context = self._get_rag_context(prompt)
            print(f"🧩 RAG Context Retrieved:\n{rag_context}\n")
            if rag_context:
                enhanced_prompt = self._prompt_manager.construct_prompt(prompt, rag_context)
        
        print(f"📝 Enhanced Prompt:\n{enhanced_prompt}\n")
        # Add current user message
        user_message = HumanMessage(content=enhanced_prompt)
        
        # Use astream_events for token-level streaming
        import asyncio
        
        full_response = ""
        try:
            # Run async streaming in sync context
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            async_gen = self._astream_response(agent, enhanced_prompt)
            while True:
                try:
                    response_text = loop.run_until_complete(async_gen.__anext__())
                    full_response = response_text
                    yield response_text
                except StopAsyncIteration:
                    break
            
            loop.close()
        except Exception as e:
            print(f"⚠️ Streaming error: {e}")
            import traceback
            traceback.print_exc()
            # Fallback to non-streaming
            result = agent.invoke({"input": enhanced_prompt})
            full_response = result.get("output", "")
            yield full_response
        
        # Update conversation history after streaming completes
        if use_history:
            self._conversation_history.append(user_message)
            if full_response:
                assistant_message = AIMessage(content=full_response)
                self._conversation_history.append(assistant_message)
    
    def invoke_with_details(self, prompt: str, use_history: bool = True) -> dict:
        """
        Invoke the agent and return detailed response including messages.
        
        Args:
            prompt: The user's input prompt
            use_history: Whether to include conversation history
            
        Returns:
            Dictionary containing messages and final response
        """
        agent = self._get_agent()
        
        # Build message list with history (limit to recent messages for performance)
        messages = []
        if use_history and self._conversation_history:
            # Keep only last 20 messages to avoid context overload
            recent_history = self._conversation_history[-20:] if len(self._conversation_history) > 20 else self._conversation_history
            messages.extend(recent_history)
        
        # Add RAG context if retriever is available
        enhanced_prompt = prompt
        if self._rag_retriever:
            rag_context = self._get_rag_context(prompt)
            if rag_context:
                enhanced_prompt = self._prompt_manager.construct_prompt(prompt, rag_context)
        
        # Invoke agent with input
        response = agent.invoke({"input": enhanced_prompt})
        
        # Store user message for history
        user_message = HumanMessage(content=enhanced_prompt)
        # Extract final response
        final_response = response.get("output", "")
        
        # Update conversation history (store only user and assistant messages)
        if use_history:
            self._conversation_history.append(user_message)
            if final_response:
                # Store the assistant's final response
                assistant_message = AIMessage(content=final_response)
                self._conversation_history.append(assistant_message)
        
        return {
            "messages": [user_message, AIMessage(content=final_response)],
            "final_response": final_response,
            "conversation_length": len(self._conversation_history)
        }
    
    def invoke_with_debug(self, prompt: str, use_history: bool = True) -> str:
        """
        Invoke the agent with debug output.
        
        Args:
            prompt: The user's input prompt
            use_history: Whether to include conversation history
            
        Returns:
            The agent's final response
        """
        response = self.invoke_with_details(prompt, use_history)
        
        print(f"======== Conversation Length: {response['conversation_length']} messages ========")
        for message in response["messages"]:
            print(f"======== Message Type: {type(message)} ========")
            print(message.content, '\n')
            
            if hasattr(message, 'tool_calls'):
                print("-------- Tool Calls --------")
                print(message.tool_calls, '\n')
        
        return {
            "messages": response["messages"],
            "final_response": response["final_response"],
            "conversation_length": len(self._conversation_history)
        }
    
    def get_conversation_history(self) -> List[BaseMessage]:
        """
        Get the current conversation history.
        
        Returns:
            List of conversation messages
        """
        return self._conversation_history.copy()
    
    def clear_conversation_history(self) -> None:
        """Clear the conversation history."""
        self._conversation_history.clear()
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the conversation.
        
        Returns:
            Dictionary with conversation statistics
        """
        user_messages = [msg for msg in self._conversation_history if isinstance(msg, HumanMessage)]
        ai_messages = [msg for msg in self._conversation_history if isinstance(msg, AIMessage)]
        
        return {
            "total_messages": len(self._conversation_history),
            "user_messages": len(user_messages),
            "ai_messages": len(ai_messages),
            "conversation_turns": len(user_messages)
        }
