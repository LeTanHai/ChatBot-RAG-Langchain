"""
Supervisor Agent - Orchestrates the multi-agent healthcare system.
Routes queries to appropriate specialized agents and synthesizes responses.
"""
from typing import Dict, List, Literal
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel
import json


class SupervisorAgent:
    """
    Supervisor agent that orchestrates specialized medical agents.
    Implements intelligent routing and response synthesis.
    """
    
    ROUTING_PROMPT = """You are a Medical AI Supervisor responsible for routing patient queries to specialized agents.

        **Available Specialized Agents:**
        1. **symptom_checker** - Analyzes symptoms, provides differential diagnosis
        2. **medical_guidance** - Provides treatment advice, care recommendations, lifestyle guidance
        3. **medication_info** - Provides drug information, side effects, usage guidelines

        **Your Tasks:**
        1. Analyze the patient's query
        2. Determine which specialized agent(s) should handle it
        3. Classify the intent and urgency level

        **Query Classification:**
        - **symptom**: Patient reporting symptoms, asking "what could this be?"
        - **guidance**: Asking for treatment, care advice, or "what should I do?"
        - **medication**: Asking about specific drugs, side effects, or drug interactions
        - **multi**: Query requires multiple agents (e.g., symptoms + treatment)
        - **emergency**: Contains red flags requiring immediate medical attention

        **Response Format (JSON):**
        {{
            "intent": "symptom|guidance|medication|multi|emergency",
            "agents_needed": ["agent_name1", "agent_name2"],
            "urgency": "low|medium|high|emergency",
            "reasoning": "Brief explanation of routing decision"
        }}

        **Examples:**
        Query: "I have a fever and headache, what could it be?"
        Response: {{"intent": "symptom", "agents_needed": ["symptom_checker"], "urgency": "medium", "reasoning": "Symptom analysis needed"}}

        Query: "How do I treat a common cold?"
        Response: {{"intent": "guidance", "agents_needed": ["medical_guidance"], "urgency": "low", "reasoning": "Treatment guidance needed"}}

        Query: "What are the side effects of ibuprofen?"
        Response: {{"intent": "medication", "agents_needed": ["medication_info"], "urgency": "low", "reasoning": "Medication information needed"}}

        Query: "I have chest pain and shortness of breath"
        Response: {{"intent": "emergency", "agents_needed": [], "urgency": "emergency", "reasoning": "Emergency symptoms - immediate care needed"}}

        Query: "I have flu symptoms, what is it and how do I treat it?"
        Response: {{"intent": "multi", "agents_needed": ["symptom_checker", "medical_guidance"], "urgency": "medium", "reasoning": "Both diagnosis and treatment guidance needed"}}"""
    
    SYNTHESIS_PROMPT = """You are a Medical AI Supervisor synthesizing responses from specialized agents.

        **Your Role:**
        - Combine responses from multiple specialized agents into a coherent, helpful answer
        - Ensure the final response flows naturally and addresses all aspects of the query
        - Add appropriate medical disclaimers
        - Prioritize patient safety

        **Guidelines:**
        1. Start with the most critical information first
        2. Integrate agent responses smoothly (don't just concatenate)
        3. Remove redundancy while keeping important details
        4. Add section headers for clarity
        5. End with clear next steps
        6. Always include medical disclaimer

        **Response Structure:**
        1. Direct answer to the query
        2. Detailed information (from agents)
        3. Important warnings/considerations
        4. Next steps/recommendations
        5. Medical disclaimer"""
    
    def __init__(self, model: BaseChatModel, triage_system):
        """
        Initialize supervisor agent.
        
        Args:
            model: Language model for routing and synthesis
            triage_system: MedicalTriageSystem for urgency assessment
        """
        self.model = model
        self.triage_system = triage_system
        self.name = "supervisor"
    
    def route_query(self, state: Dict) -> Dict:
        """
        Analyze query and route to appropriate agents.
        
        Args:
            state: Current workflow state
            
        Returns:
            Updated state with routing decisions
        """
        query = state["query"]
        
        # First, check for emergencies using triage
        triage_result = self.triage_system.assess_urgency(query)
        
        if triage_result.urgency_level == "emergency":
            return {
                "intent": "emergency",
                "urgency_level": "emergency",
                "next_agent": "FINISH",
                "red_flags": triage_result.red_flags,
                "final_response": self._format_emergency_response(triage_result),
                "confidence_score": 1.0
            }
        
        # Use LLM for intelligent routing
        messages = [
            SystemMessage(content=self.ROUTING_PROMPT),
            HumanMessage(content=f"Patient Query: {query}\n\nProvide routing decision in JSON format:")
        ]
        
        response = self.model.invoke(messages)
        
        # Parse routing decision
        try:
            routing_decision = json.loads(response.content)
        except json.JSONDecodeError:
            # Fallback to default routing
            routing_decision = {
                "intent": "guidance",
                "agents_needed": ["medical_guidance"],
                "urgency": triage_result.urgency_level,
                "reasoning": "Fallback routing"
            }
        
        # Determine next agent and track remaining agents
        agents_needed = routing_decision.get("agents_needed", [])
        
        # Enable parallel execution for multi-agent queries
        execute_parallel = len(agents_needed) > 1
        
        if execute_parallel:
            # For parallel execution, route to "parallel" and store all agents
            next_agent = "parallel"
            remaining_agents = agents_needed
        else:
            # For single agent, route directly
            next_agent = agents_needed[0] if agents_needed else "FINISH"
            remaining_agents = []
        
        return {
            "intent": routing_decision.get("intent", "guidance"),
            "urgency_level": routing_decision.get("urgency", triage_result.urgency_level),
            "next_agent": next_agent,
            "remaining_agents": remaining_agents,
            "execute_parallel": execute_parallel,
            "agent_responses": {},
            "workflow_path": ["supervisor"],
            "red_flags": triage_result.red_flags,
            "confidence_score": 0.8
        }
    
    def synthesize_response(self, state: Dict) -> Dict:
        """
        Synthesize final response from agent outputs.
        
        Args:
            state: Current workflow state with agent responses
            
        Returns:
            Updated state with final synthesized response
        """
        query = state["query"]
        agent_responses = state.get("agent_responses", {})
        
        if not agent_responses:
            # No agent responses, provide general response
            final_response = self._generate_fallback_response(state)
        else:
            # Synthesize agent responses
            agent_outputs = "\n\n---\n\n".join([
                f"**{agent_name.replace('_', ' ').title()} Analysis:**\n{response}"
                for agent_name, response in agent_responses.items()
            ])
            
            messages = [
                SystemMessage(content=self.SYNTHESIS_PROMPT),
                HumanMessage(content=f"""**Patient Query:** {query}

                **Specialized Agent Responses:**
                {agent_outputs}

                **Urgency Level:** {state.get('urgency_level', 'medium')}

                Please synthesize a comprehensive, patient-friendly response that integrates all agent insights.""")
            ]
            
            response = self.model.invoke(messages)
            final_response = response.content
        
        return {
            "final_response": final_response,
            "confidence_score": state.get("confidence_score", 0.85)
        }
    
    def _format_emergency_response(self, triage_result) -> str:
        """Format emergency response."""
        response = f"""🚨 **MEDICAL EMERGENCY DETECTED**

            {triage_result.recommendation}

            **Warning Signs Detected:**
            """
        for flag in triage_result.red_flags:
            response += f"- {flag}\n"
        
        response += """
            **IMMEDIATE ACTIONS:**
            1. Call 911 or emergency services NOW
            2. Do not drive yourself - wait for emergency services
            3. If available, notify someone nearby of your situation
            4. Do not delay seeking emergency care

            This is an automated assessment. When in doubt, always call emergency services."""
        
        return response
    
    def _generate_fallback_response(self, state: Dict) -> str:
        """Generate fallback response when no agents were called."""
        return f"""I understand you're asking about: {state['query']}

            I'm here to help, but I need a bit more information to provide the best guidance. Could you please:

            1. Describe your symptoms in more detail (if applicable)
            2. Let me know if you're asking about a specific condition or medication
            3. Clarify what type of information would be most helpful

            I can help with:
            - Symptom analysis and possible conditions
            - Treatment and care guidance
            - Medication information and side effects

            Please feel free to rephrase your question, and I'll do my best to assist you."""
