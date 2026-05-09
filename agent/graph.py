from langgraph.graph import StateGraph, START, END

from agent.state import AgentState
from agent.nodes import (
    guardrail_node, after_guardrail_router, rejection_node,
    company_detector_node,
    retriever_node, aggregator_node, agent_node,
    critic_node, after_critic_router, ungrounded_response_node,
    query_rewriter_node, planner_node
)


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("guardrail", guardrail_node)
    graph.add_node("rejection", rejection_node)
    graph.add_node("company_detector", company_detector_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("aggregator", aggregator_node)
    graph.add_node("agent", agent_node)
    graph.add_node("critic", critic_node)
    graph.add_node("query_rewriter", query_rewriter_node)
    graph.add_node("ungrounded_response", ungrounded_response_node)

    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges("guardrail", after_guardrail_router)
    graph.add_edge("rejection", END)
    graph.add_conditional_edges("company_detector", planner_node)
    graph.add_edge("retriever", "aggregator")
    graph.add_edge("aggregator", "agent")
    graph.add_edge("agent", "critic")
    graph.add_conditional_edges("critic", after_critic_router, {"end": END, "rewrite": "query_rewriter", "ungrounded_response": "ungrounded_response"})
    graph.add_edge("ungrounded_response", END)
    graph.add_conditional_edges("query_rewriter", planner_node)

    return graph.compile()


app = build_graph()
