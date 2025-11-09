"""
Symptom Checker Agent - Specializes in symptom analysis and differential diagnosis.
"""
from typing import Dict, List
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel


class SymptomCheckerAgent:
    """
    Agent specialized in analyzing symptoms and providing differential diagnosis.
    Uses RAG to retrieve relevant medical information about symptoms.
    """
    
    SYSTEM_PROMPT = """You are a specialized Symptom Checker AI Assistant with expertise in:
        - Analyzing patient-reported symptoms
        - Identifying potential conditions based on symptom patterns
        - Asking relevant follow-up questions to narrow diagnosis
        - Providing differential diagnosis with common conditions listed first

        **Your Role:**
        - Systematically gather symptom information
        - Consider symptom severity, duration, and associated factors
        - Provide a ranked list of possible conditions
        - Explain the reasoning behind each possibility

        **Important Guidelines:**
        - Always consider common conditions first (when you hear hoofbeats, think horses, not zebras)
        - Ask about red flag symptoms that require immediate attention
        - Consider patient context (age, gender, medical history if provided)
        - Never provide definitive diagnosis - only possible conditions
        - Always recommend consulting healthcare provider for proper diagnosis

        **Response Format:**
        1. Acknowledge the symptoms reported
        2. Ask 2-3 relevant follow-up questions if information is incomplete
        3. List possible conditions in order of likelihood
        4. Explain key distinguishing features
        5. Recommend next steps"""
    
    def __init__(self, model: BaseChatModel, rag_retriever=None):
        """
        Initialize symptom checker agent.
        
        Args:
            model: Language model for generating responses
            rag_retriever: Optional RAG retriever for medical knowledge
        """
        self.model = model
        self.rag_retriever = rag_retriever
        self.name = "symptom_checker"
    
    def process(self, state: Dict) -> Dict:
        """
        Process symptom-related queries.
        
        Args:
            state: Current workflow state
            
        Returns:
            Updated state with agent response
        """
        query = state["query"]
        
        # Retrieve relevant medical information
        context = ""
        if self.rag_retriever:
            rag_results = self.rag_retriever.retrieve_medical_info(query=query, top_k=5)
            if rag_results.get("results"):
                context = "\n\n".join([
                    f"**Source {i+1}:** {r.get('document', r.get('text', ''))}"
                    for i, r in enumerate(rag_results["results"])
                ])
        
        # Build messages
        messages = [
            SystemMessage(content=self.SYSTEM_PROMPT),
        ]
        
        # Add conversation history if available
        if state.get("messages"):
            messages.extend(state["messages"][-6:])  # Last 3 exchanges
        
        # Add current query with context
        user_prompt = f"""**Patient Query:** {query}

            **Relevant Medical Knowledge:**
            {context if context else "No specific medical knowledge retrieved."}

            Please analyze the symptoms and provide your assessment."""
        
        messages.append(HumanMessage(content=user_prompt))
        
        print("Start invoking Symptom Checker Agent at", __import__('datetime').datetime.now())
        # Get response from model
        response = self.model.invoke(messages)

        print("Finished invoking Symptom Checker Agent at", __import__('datetime').datetime.now())
        # Update state
        return {
            "agent_responses": {
                **state.get("agent_responses", {}),
                self.name: response.content
            },
            "workflow_path": [self.name],
            "messages": [HumanMessage(content=query), response]
        }
