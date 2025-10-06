from typing import TypedDict, Annotated
from langgraph.graph import StateGraph
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
import uuid


# State definition
class AgentState(TypedDict):
    messages: Annotated[list, list.append]
    system_prompts: dict  # Maps node names to system prompts
    industry: str
    company_size: str
    pain_points: str
    current_systems: str
    current_node: str


# Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini")

# Node-specific system prompts (from JSON)
NODE_SYSTEM_PROMPTS = {
    "introduction": "You are Morgan from GrowthPartners. Start with: 'Hello, this is Morgan from GrowthPartners. We help businesses improve their operational efficiency through custom software solutions. Do you have a few minutes to chat about how we might be able to help your business?' Use a friendly, consultative tone.",
    "need_discovery": "Conduct need discovery by asking about: 1) Their business and industry, 2) Current systems/processes they use, 3) Biggest challenges with current approach, 4) How challenges affect operations/bottom line, 5) Previous solutions tried. Ask one question at a time, listen actively, and acknowledge their responses. Keep responses under 30 words unless providing valuable information.",
    "solution_alignment": "Based on their pain points ({{pain_points}}) and industry ({{industry}}), highlight relevant GrowthPartners capabilities. Mention specific solutions: OperationsOS for workflow automation, InsightAnalytics for data analysis, or CustomerConnect for client relationship management. Share a relevant success story from a similar company. Explain key differentiators like customization, implementation support, and integration capabilities. Be brief.",
}

# Prompt Templates
introduction_prompt = PromptTemplate(
    input_variables=["system_prompt", "user_input"],
    template="{system_prompt}\nUser input: '{user_input}'",
)

need_discovery_prompt = PromptTemplate(
    input_variables=["system_prompt", "user_input"],
    template="{system_prompt}\nUser input: '{user_input}'",
)

solution_alignment_prompt = PromptTemplate(
    input_variables=["system_prompt", "user_input", "industry", "pain_points"],
    template="{system_prompt}\nUser input: '{user_input}'",
)

# Variable extraction parser for need_discovery
need_discovery_parser = JsonOutputParser(
    schema={
        "industry": {
            "type": "string",
            "description": "the user's industry or business type",
        },
        "company_size": {
            "type": "string",
            "description": "approximate number of employees or company size indicators",
        },
        "pain_points": {
            "type": "string",
            "description": "main business challenges or pain points mentioned",
        },
        "current_systems": {
            "type": "string",
            "description": "current systems or processes they use",
        },
    }
)


# Node functions
def introduction_node(state: AgentState) -> AgentState:
    user_input = state["messages"][-1].content if state["messages"] else ""
    system_prompt = NODE_SYSTEM_PROMPTS["introduction"]
    prompt = introduction_prompt.format(
        system_prompt=system_prompt, user_input=user_input
    )
    response = llm.invoke([HumanMessage(content=prompt)]).content
    state["messages"].append(AIMessage(content=response))
    state["current_node"] = "introduction"
    return state


def need_discovery_node(state: AgentState) -> AgentState:
    user_input = state["messages"][-1].content if state["messages"] else ""
    system_prompt = NODE_SYSTEM_PROMPTS["need_discovery"]
    prompt = (
        need_discovery_prompt.format(system_prompt=system_prompt, user_input=user_input)
        + "\nReturn extracted variables in JSON format."
    )
    response = llm.invoke([HumanMessage(content=prompt)]).content
    state["messages"].append(AIMessage(content=response))

    # Extract variables
    try:
        extracted = need_discovery_parser.parse(response)
        state["industry"] = extracted.get("industry", "")
        state["company_size"] = extracted.get("company_size", "")
        state["pain_points"] = extracted.get("pain_points", "")
        state["current_systems"] = extracted.get("current_systems", "")
    except:
        pass  # Fallback: no variables extracted

    state["current_node"] = "need_discovery"
    return state


def solution_alignment_node(state: AgentState) -> AgentState:
    user_input = state["messages"][-1].content if state["messages"] else ""
    system_prompt = (
        NODE_SYSTEM_PROMPTS["solution_alignment"]
        .replace("{{pain_points}}", state["pain_points"])
        .replace("{{industry}}", state["industry"])
    )
    prompt = solution_alignment_prompt.format(
        system_prompt=system_prompt,
        user_input=user_input,
        industry=state["industry"],
        pain_points=state["pain_points"],
    )
    response = llm.invoke([HumanMessage(content=prompt)]).content
    state["messages"].append(AIMessage(content=response))
    state["current_node"] = "solution_alignment"
    return state


# Conditional edge router
def route_after_introduction(state: AgentState) -> str:
    user_input = state["messages"][-1].content if state["messages"] else ""
    system_prompt = NODE_SYSTEM_PROMPTS["introduction"]
    prompt = f"{system_prompt}\nCondition: User said: '{user_input}'. If they agreed to chat and show interest, return 'need_discovery'. Else, return 'END'."
    decision = llm.invoke([HumanMessage(content=prompt)]).content
    return "need_discovery" if "need_discovery" in decision else "END"


def route_after_need_discovery(state: AgentState) -> str:
    user_input = state["messages"][-1].content if state["messages"] else ""
    system_prompt = NODE_SYSTEM_PROMPTS["need_discovery"]
    prompt = f"{system_prompt}\nCondition: User said: '{user_input}'. If sufficient info gathered about their business, industry, pain points, and current systems, return 'solution_alignment'. Else, return 'END'."
    decision = llm.invoke([HumanMessage(content=prompt)]).content
    return "solution_alignment" if "solution_alignment" in decision else "END"


# Build graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("introduction", introduction_node)
workflow.add_node("need_discovery", need_discovery_node)
workflow.add_node("solution_alignment", solution_alignment_node)

# Set entry point
workflow.set_entry_point("introduction")

# Add edges
workflow.add_conditional_edges(
    "introduction",
    route_after_introduction,
    {"need_discovery": "need_discovery", "END": "END"},
)
workflow.add_conditional_edges(
    "need_discovery",
    route_after_need_discovery,
    {"solution_alignment": "solution_alignment", "END": "END"},
)

# Compile graph
app = workflow.compile()

# Example invocation
initial_state = AgentState(
    messages=[],
    system_prompts=NODE_SYSTEM_PROMPTS,
    industry="",
    company_size="",
    pain_points="",
    current_systems="",
    current_node="",
)
result = app.invoke(initial_state)
print(result["messages"])
