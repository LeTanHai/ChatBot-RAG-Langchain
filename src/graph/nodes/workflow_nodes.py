"""
LangGraph nodes for the healthcare assistant workflow.
Each node represents a step in the multi-agent orchestration.
"""
from typing import Dict
from src.graph.state import HealthcareState


def supervisor_router_node(state: HealthcareState, supervisor_agent) -> Dict:
    """
    Supervisor routing node - analyzes query and routes to appropriate agent.
    
    Args:
        state: Current workflow state
        supervisor_agent: SupervisorAgent instance
        
    Returns:
        Updated state with routing decisions
    """
    result = supervisor_agent.route_query(state)
    return result


def symptom_checker_node(state: HealthcareState, symptom_agent) -> Dict:
    """
    Symptom checker node - analyzes symptoms and provides differential diagnosis.
    
    Args:
        state: Current workflow state
        symptom_agent: SymptomCheckerAgent instance
        
    Returns:
        Updated state with symptom analysis
    """
    result = symptom_agent.process(state)
    
    # Check if more agents are needed
    remaining_agents = state.get("remaining_agents", [])
    if remaining_agents:
        # Route to next agent in queue
        next_agent = remaining_agents[0]
        result["next_agent"] = next_agent
        result["remaining_agents"] = remaining_agents[1:]
    else:
        # No more agents, go to synthesis
        result["next_agent"] = "FINISH"
    
    return result


def medical_guidance_node(state: HealthcareState, guidance_agent) -> Dict:
    """
    Medical guidance node - provides treatment advice and care recommendations.
    
    Args:
        state: Current workflow state
        guidance_agent: MedicalGuidanceAgent instance
        
    Returns:
        Updated state with medical guidance
    """
    result = guidance_agent.process(state)
    
    # Check if more agents are needed
    remaining_agents = state.get("remaining_agents", [])
    if remaining_agents:
        # Route to next agent in queue
        next_agent = remaining_agents[0]
        result["next_agent"] = next_agent
        result["remaining_agents"] = remaining_agents[1:]
    else:
        # No more agents, go to synthesis
        result["next_agent"] = "FINISH"
    
    return result


def medication_info_node(state: HealthcareState, medication_agent) -> Dict:
    """
    Medication info node - provides drug information and guidance.
    
    Args:
        state: Current workflow state
        medication_agent: MedicationInfoAgent instance
        
    Returns:
        Updated state with medication information
    """
    result = medication_agent.process(state)
    
    # Check if more agents are needed
    remaining_agents = state.get("remaining_agents", [])
    if remaining_agents:
        # Route to next agent in queue
        next_agent = remaining_agents[0]
        result["next_agent"] = next_agent
        result["remaining_agents"] = remaining_agents[1:]
    else:
        # No more agents, go to synthesis
        result["next_agent"] = "FINISH"
    
    return result


def synthesis_node(state: HealthcareState, supervisor_agent) -> Dict:
    """
    Synthesis node - combines agent responses into final answer.
    
    Args:
        state: Current workflow state
        supervisor_agent: SupervisorAgent instance
        
    Returns:
        Updated state with final synthesized response
    """
    result = supervisor_agent.synthesize_response(state)
    result["next_agent"] = "FINISH"
    return result


def parallel_agents_node(state: HealthcareState, symptom_agent, guidance_agent, medication_agent) -> Dict:
    """
    Parallel agents node - executes multiple agents concurrently using asyncio.
    
    Args:
        state: Current workflow state
        symptom_agent: SymptomCheckerAgent instance
        guidance_agent: MedicalGuidanceAgent instance
        medication_agent: MedicationInfoAgent instance
        
    Returns:
        Updated state with all agent responses
    """
    import asyncio
    import time
    from functools import partial
    
    agents_to_run = state.get("remaining_agents", [])
    agent_map = {
        "symptom_checker": symptom_agent,
        "medical_guidance": guidance_agent,
        "medication_info": medication_agent
    }
    
    print(f"🔄 [PARALLEL] Starting {len(agents_to_run)} agents: {agents_to_run}")
    start_time = time.time()
    
    async def run_agent_async(agent, agent_name, state):
        """Run a single agent asynchronously."""
        print(f"  ▶️  [{agent_name}] Starting at {time.strftime('%H:%M:%S')}")
        agent_start = time.time()
        try:
            # Run in thread pool since process() is synchronous
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, partial(agent.process, state))
            duration = time.time() - agent_start
            print(f"  ✅ [{agent_name}] Completed in {duration:.2f}s")
            return agent_name, result, None
        except Exception as e:
            duration = time.time() - agent_start
            print(f"  ❌ [{agent_name}] Failed after {duration:.2f}s: {e}")
            return agent_name, None, str(e)
    
    async def run_all_agents():
        """Run all agents concurrently."""
        tasks = [
            run_agent_async(agent_map[agent_name], agent_name, state)
            for agent_name in agents_to_run
            if agent_name in agent_map
        ]
        return await asyncio.gather(*tasks)
    
    # Execute agents in parallel
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    
    results_list = loop.run_until_complete(run_all_agents())
    
    # Merge results
    results = {}
    workflow_paths = []
    for agent_name, result, error in results_list:
        if result and "agent_responses" in result:
            results.update(result["agent_responses"])
        if result and "workflow_path" in result:
            workflow_paths.extend(result["workflow_path"])
    
    total_duration = time.time() - start_time
    print(f"🎯 [PARALLEL] All agents completed in {total_duration:.2f}s")
    
    # Return updated state
    return {
        "agent_responses": {**state.get("agent_responses", {}), **results},
        "workflow_path": workflow_paths,
        "next_agent": "FINISH",
        "execute_parallel": False
    }


def should_continue(state: HealthcareState) -> str:
    """
    Conditional edge function - determines next node in workflow.
    
    Args:
        state: Current workflow state
        
    Returns:
        Name of next node to execute
    """
    next_agent = state.get("next_agent", "FINISH")
    
    # Map agent names to node names
    agent_to_node = {
        "symptom_checker": "symptom_checker",
        "medical_guidance": "medical_guidance",
        "medication_info": "medication_info",
        "parallel": "parallel",
        "FINISH": "synthesis"
    }
    
    return agent_to_node.get(next_agent, "synthesis")
