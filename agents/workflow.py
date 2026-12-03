from langgraph.graph import StateGraph
from state import ResolutionState
from dataclasses import asdict
import agents

def construct_graph():
    workflow = StateGraph(ResolutionState)

    # Set up nodes with all agents
    workflow.add_node("analyzer", agents.analyzer_agent)
    workflow.add_node("investigator", agents.investigator_agent)
    workflow.add_node("planner", agents.planner_agent)
    workflow.add_node("communicator", agents.communicator_agent)
    workflow.add_node("escalation", agents.escalation_agent)

    # Set ending for the workflow
    workflow.add_node("end", lambda state: asdict(state))  # Does litterally nothing.

    # Create workflow structure
    workflow.set_entry_point("analyzer")
    workflow.add_edge("analyzer", "investigator")
    workflow.add_edge("investigator", "planner")
    workflow.add_edge("planner", "communicator")
    workflow.add_edge("communicator", "escalation")

    # Add the ending edge
    workflow.add_edge("escalation", "end")

    # Set the ending as the end function
    workflow.set_finish_point("end")

    return workflow.compile()