from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
import uuid


# State definition
class AgentState(TypedDict):
    messages: Annotated[list, list.append]
    industry: str
    pain_points: str
    contact_email: str
    preferred_meeting_time: str
    current_node: str


# Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini")


# Node functions
def introduction_node(state: AgentState) -> AgentState:
    prompt = """You are Morgan from GrowthPartners. Say: 'Hello, this is Morgan from GrowthPartners. Do you have a few minutes to chat about how we might help your business?'"""
    response = llm.invoke([HumanMessage(content=prompt)]).content
    state["messages"].append(AIMessage(content=response))
    state["current_node"] = "introduction"
    return state


def need_discovery_node(state: AgentState) -> AgentState:
    prompt = """Ask about their industry: 'Could you tell me about your business and the industry you're in?' Extract industry from response."""
    user_response = state["messages"][-1].content if state["messages"] else ""
    response = llm.invoke(
        [HumanMessage(content=f"{prompt}\nUser: {user_response}")]
    ).content
    state["messages"].append(AIMessage(content=response))
    state["industry"] = extract_variable(response, "industry")  # Simplified extraction
    state["current_node"] = "need_discovery"
    return state


def qualified_handoff_node(state: AgentState) -> AgentState:
    prompt = """Say: 'I think it would be valuable to have you speak with our sales rep. Would you be available for a 30-minute call this week?' Extract email and time."""
    response = llm.invoke([HumanMessage(content=prompt)]).content
    state["messages"].append(AIMessage(content=response))
    state["contact_email"] = extract_variable(response, "email")  # Simplified
    state["preferred_meeting_time"] = extract_variable(response, "time")  # Simplified
    state["current_node"] = "qualified_handoff"
    return state


def hangup_node(state: AgentState) -> AgentState:
    prompt = """Say: 'Thank you for taking the time to chat today. Have a great day!'"""
    response = llm.invoke([HumanMessage(content=prompt)]).content
    state["messages"].append(AIMessage(content=response))
    state["current_node"] = "hangup"
    return state


# Simplified variable extraction (replace with proper parsing logic)
def extract_variable(response: str, variable: str) -> str:
    return f"extracted_{variable}"  # Placeholder


# Conditional edge router
def route_after_introduction(state: AgentState) -> str:
    user_response = state["messages"][-1].content if state["messages"] else ""
    prompt = f"User said: '{user_response}'. If they agreed to chat, return 'need_discovery'. Else, return 'hangup'."
    decision = llm.invoke([HumanMessage(content=prompt)]).content
    return "need_discovery" if "need_discovery" in decision else "hangup"


def route_after_need_discovery(state: AgentState) -> str:
    user_response = state["messages"][-1].content if state["messages"] else ""
    prompt = f"User said: '{user_response}'. If sufficient info gathered, return 'qualified_handoff'. Else, return 'hangup'."
    decision = llm.invoke([HumanMessage(content=prompt)]).content
    return "qualified_handoff" if "qualified_handoff" in decision else "hangup"


def route_after_qualified_handoff(state: AgentState) -> str:
    return "hangup"  # Always end after handoff in this simplified version


# Build graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("introduction", introduction_node)
workflow.add_node("need_discovery", need_discovery_node)
workflow.add_node("qualified_handoff", qualified_handoff_node)
workflow.add_node("hangup", hangup_node)

# Set entry point
workflow.set_entry_point("introduction")

# Add edges
workflow.add_conditional_edges(
    "introduction",
    route_after_introduction,
    {"need_discovery": "need_discovery", "hangup": "hangup"},
)
workflow.add_conditional_edges(
    "need_discovery",
    route_after_need_discovery,
    {"qualified_handoff": "qualified_handoff", "hangup": "hangup"},
)
workflow.add_conditional_edges(
    "qualified_handoff", route_after_qualified_handoff, {"hangup": "hangup"}
)

# Compile graph
app = workflow.compile()

# Example invocation
initial_state = AgentState(
    messages=[],
    industry="",
    pain_points="",
    contact_email="",
    preferred_meeting_time="",
    current_node="",
)
result = app.invoke(initial_state)
print(result["messages"])
