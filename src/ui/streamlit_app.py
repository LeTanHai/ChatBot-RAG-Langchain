"""
Streamlit web application for the AI agent.
"""
import streamlit as st
from src.services import initialize_agent_service


# Initialize agent service once at module load (startup)
# Streamlit's @st.cache_resource ensures it's only created once and reused
@st.cache_resource
def get_agent_service():
    """
    Get the singleton agent service instance.
    Called once at startup, then cached by Streamlit.
    """
    # Use multi-agent system by default (set to False for simple agent)
    return initialize_agent_service(use_multi_agent=True)


def main():
    """Main application function."""
    st.set_page_config(
        page_title="🏥 Healthcare AI Assistant",
        page_icon="🏥",
        layout="wide"
    )
    
    st.title("🏥 Multi-Agent Healthcare AI Assistant")
    st.caption("Powered by LangGraph • Supervisor Pattern • RAG System")
    
    # Get the cached agent service
    agent_service = get_agent_service()
    
    # Initialize chat history and conversations list
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "conversations" not in st.session_state:
        st.session_state.conversations = []
    if "current_conversation_id" not in st.session_state:
        st.session_state.current_conversation_id = None
    
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # New conversation button
        if st.button("➕ New Chat", use_container_width=True):
            # Start new conversation
            st.session_state.messages = []
            st.session_state.current_conversation_id = None
            agent_service.clear_conversation_history()
            st.rerun()
        
        st.divider()
        
        # Display conversation history
        if st.session_state.conversations:
            st.subheader("💬 Chat History")
            for conv in reversed(st.session_state.conversations):
                # Create a button for each conversation
                if st.button(
                    f"📝 {conv['title']}", 
                    key=f"conv_{conv['id']}",
                    use_container_width=True,
                    type="secondary" if st.session_state.current_conversation_id != conv['id'] else "primary"
                ):
                    # Load selected conversation
                    st.session_state.current_conversation_id = conv['id']
                    st.session_state.messages = conv['messages'].copy()
                    # Rebuild agent history from loaded messages
                    # agent_service.clear_conversation_history()
                    st.rerun()
            
            st.divider()
        
        # Display conversation statistics
        st.subheader("📊 Conversation Stats")
        summary = agent_service.get_conversation_summary()
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Turns", summary["conversation_turns"])
        with col2:
            st.metric("Messages", summary["total_messages"])
        
        # Clear history button
        st.divider()
        if st.button("🗑️ Clear All History", use_container_width=True):
            agent_service.clear_conversation_history()
            st.session_state.messages = []
            st.session_state.conversations = []
            st.session_state.current_conversation_id = None
            st.success("✅ All history cleared!")
            st.rerun()
        
        # Memory toggle
        st.divider()
        use_memory = st.toggle("💭 Use Memory", value=True, help="Toggle conversation memory on/off")
        
        st.divider()
        st.info("💡 Ask questions about weather, locations, or any topic! I'll remember our conversation.")
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Check if we need to get a response (last message is from user and no response yet)
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        # Get the last user query
        last_query = st.session_state.messages[-1]["content"]
        
        # Get agent response with real streaming
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            
            try:
                # Show thinking indicator before streaming starts
                message_placeholder.markdown("🤔 Thinking...")
                
                # Use Streamlit's write_stream (recommended for automatic smooth rendering)
                def response_generator():
                    previous_response = ""
                    for response_text in agent_service.stream(last_query, use_history=use_memory):
                        # Yield only the new tokens added since last iteration
                        new_tokens = response_text[len(previous_response):]
                        previous_response = response_text
                        if new_tokens:
                            yield new_tokens
                
                full_response = message_placeholder.write_stream(response_generator())
                    
                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": full_response})
                    
                # Update the current conversation
                if st.session_state.current_conversation_id is not None:
                    for conv in st.session_state.conversations:
                        if conv["id"] == st.session_state.current_conversation_id:
                            conv["messages"] = st.session_state.messages.copy()
                            break
                
                # Rerun to update sidebar stats
                st.rerun()
            except Exception as e:
                error_msg = f"❌ An error occurred: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
                    
                # Update conversation with error
                if st.session_state.current_conversation_id is not None:
                    for conv in st.session_state.conversations:
                        if conv["id"] == st.session_state.current_conversation_id:
                            conv["messages"] = st.session_state.messages.copy()
                            break
                
                # Rerun to show the complete conversation
                st.rerun()
    
    # Get user input
    if query := st.chat_input("Ask me anything..."):
        # Add user message to chat history FIRST
        st.session_state.messages.append({"role": "user", "content": query})
        
        # If this is the first message in a new conversation, create conversation entry
        if st.session_state.current_conversation_id is None:
            conversation_title = query[:50] + ("..." if len(query) > 50 else "")
            new_conv_id = len(st.session_state.conversations)
            st.session_state.conversations.append({
                "id": new_conv_id,
                "title": conversation_title,
                "messages": st.session_state.messages.copy()
            })
            st.session_state.current_conversation_id = new_conv_id
        else:
            # Update existing conversation
            for conv in st.session_state.conversations:
                if conv["id"] == st.session_state.current_conversation_id:
                    conv["messages"] = st.session_state.messages.copy()
                    break
        
        # Rerun to display the user message in sidebar and main chat BEFORE processing
        st.rerun()


if __name__ == "__main__":
    main()
