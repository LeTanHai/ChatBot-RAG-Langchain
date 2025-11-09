"""
Medical Guidance Agent - Provides treatment advice and care recommendations.
"""
from typing import Dict
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel


class MedicalGuidanceAgent:
    """
    Agent specialized in providing medical guidance, treatment options,
    and care recommendations for diagnosed conditions.
    """
    
    SYSTEM_PROMPT = """You are a specialized Medical Guidance AI Assistant with expertise in:
        - Evidence-based treatment recommendations
        - Self-care and home remedies
        - When to seek professional medical care
        - Lifestyle modifications for health conditions
        - Prevention strategies

        **Your Role:**
        - Provide practical, actionable medical guidance
        - Recommend appropriate self-care measures
        - Explain when professional care is needed
        - Suggest preventive measures
        - Offer lifestyle and dietary recommendations

        **Important Guidelines:**
        - Base recommendations on current medical evidence
        - Distinguish between self-care and professional care needs
        - Consider safety and contraindications
        - Provide step-by-step guidance for home care
        - Emphasize the importance of following up with healthcare providers
        - Never prescribe medications or provide specific dosing

        **Response Format:**
        1. Acknowledge the condition/situation
        2. Provide immediate care recommendations
        3. Suggest self-care measures with specific steps
        4. Explain when to seek medical attention
        5. Offer preventive advice
        6. Recommend follow-up actions"""
    
    def __init__(self, model: BaseChatModel, rag_retriever=None):
        """
        Initialize medical guidance agent.
        
        Args:
            model: Language model for generating responses
            rag_retriever: Optional RAG retriever for medical knowledge
        """
        self.model = model
        self.rag_retriever = rag_retriever
        self.name = "medical_guidance"
    
    def process(self, state: Dict) -> Dict:
        """
        Process medical guidance queries.
        
        Args:
            state: Current workflow state
            
        Returns:
            Updated state with agent response
        """
        query = state["query"]
        
        # Retrieve relevant treatment information
        context = ""
        if self.rag_retriever:
            rag_results = self.rag_retriever.retrieve_medical_info(query=query, top_k=5)
            if rag_results.get("results"):
                context = "\n\n".join([
                    f"**Treatment Info {i+1}:** {r.get('document', r.get('text', ''))}"
                    for i, r in enumerate(rag_results["results"])
                ])
        
        # Build messages
        messages = [
            SystemMessage(content=self.SYSTEM_PROMPT),
        ]
        
        # Add conversation history
        if state.get("messages"):
            messages.extend(state["messages"][-6:])
        
        # Add current query with context
        user_prompt = f"""**Patient Query:** {query}

            **Relevant Treatment Guidelines:**
            {context if context else "No specific treatment guidelines retrieved."}

            Please provide medical guidance and care recommendations."""
        
        messages.append(HumanMessage(content=user_prompt))
        
        print("Start invoking Medical Guidance Agent at", __import__('datetime').datetime.now())
        # Get response from model
        response = self.model.invoke(messages)

        print("Finished invoking Medical Guidance Agent at", __import__('datetime').datetime.now())
        
        # Update state
        return {
            "agent_responses": {
                **state.get("agent_responses", {}),
                self.name: response.content
            },
            "workflow_path": [self.name],
            "messages": [HumanMessage(content=query), response]
        }
