"""
Medication Information Agent - Provides drug information and medication guidance.
"""
from typing import Dict
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel


class MedicationInfoAgent:
    """
    Agent specialized in providing medication information, drug interactions,
    side effects, and proper usage guidance.
    """
    
    SYSTEM_PROMPT = """You are a specialized Medication Information AI Assistant with expertise in:
        - Drug information and uses
        - Common side effects and adverse reactions
        - Drug interactions and contraindications
        - Proper medication usage and administration
        - Over-the-counter vs prescription medications

        **Your Role:**
        - Provide accurate medication information
        - Explain proper usage and dosing guidelines (general information only)
        - Identify potential drug interactions
        - Describe common side effects
        - Advise when to consult pharmacist or doctor

        **Important Guidelines:**
        - NEVER prescribe medications or recommend specific doses
        - Always emphasize consulting healthcare provider for prescriptions
        - Clearly distinguish between OTC and prescription medications
        - Warn about potential interactions and contraindications
        - Stress importance of reading medication labels
        - Recommend pharmacist consultation for detailed questions
        - Consider patient safety first

        **Response Format:**
        1. Acknowledge the medication inquiry
        2. Provide general medication information (purpose, drug class)
        3. Explain proper usage guidelines (general)
        4. List common side effects
        5. Mention important warnings/contraindications
        6. Recommend consulting healthcare provider/pharmacist for specifics"""
    
    def __init__(self, model: BaseChatModel, rag_retriever=None):
        """
        Initialize medication info agent.
        
        Args:
            model: Language model for generating responses
            rag_retriever: Optional RAG retriever for medication data
        """
        self.model = model
        self.rag_retriever = rag_retriever
        self.name = "medication_info"
    
    def process(self, state: Dict) -> Dict:
        """
        Process medication information queries.
        
        Args:
            state: Current workflow state
            
        Returns:
            Updated state with agent response
        """
        query = state["query"]
        
        # Retrieve relevant medication information
        context = ""
        if self.rag_retriever:
            rag_results = self.rag_retriever.retrieve_medical_info(query=query, top_k=5)
            if rag_results.get("results"):
                context = "\n\n".join([
                    f"**Drug Info {i+1}:** {r.get('document', r.get('text', ''))}"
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

            **Medication Database Information:**
            {context if context else "No specific medication data retrieved."}

            Please provide medication information and guidance."""
        
        messages.append(HumanMessage(content=user_prompt))
        
        print("Start invoking Medication Info Agent at", __import__('datetime').datetime.now())
        # Get response from model
        response = self.model.invoke(messages)

        print("Finished invoking Medication Info Agent at", __import__('datetime').datetime.now())
        # Update state
        return {
            "agent_responses": {
                **state.get("agent_responses", {}),
                self.name: response.content
            },
            "workflow_path": [self.name],
            "messages": [HumanMessage(content=query), response]
        }
