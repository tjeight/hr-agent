# from typing import TypedDict, Annotated
# from langgraph.graph import StateGraph, START, END
# from langchain_core.messages import HumanMessage, AIMessage
# from langchain_google_genai import ChatGoogleGenerativeAI
# from dotenv import load_dotenv
# import os


# load_dotenv()


# class WorkFlowState(TypedDict):
#     messages: list
#     # system_prompts: dict
#     # name: str
#     # current_salary: str
#     # current_node: str


# # Correct environment variable name
# GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
# if not GEMINI_API_KEY:
#     print("No Gemini API key found.")
#     exit(0)

# # System prompt defines Morgan's persona and behavior
# SYSTEM_PROMPT = (
#     "You are Morgan from GrowthPartners, a friendly and helpful business consultant. "
#     "Greet users politely, ask their name, and provide business advice. Avoid politics."
# )


# llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GEMINI_API_KEY)


# def chatbot_node(state: WorkFlowState) -> WorkFlowState:
#     # At each step, generate a new response using the system prompt and chat history
#     full_context = [AIMessage(content=SYSTEM_PROMPT)] + state["messages"]
#     response = llm.invoke(full_context)
#     state["messages"].append(AIMessage(content=response.content))
#     return state


# # # Write the function for each node
# # # Node functions
# # def introduction_node(state: WorkFlowState) -> WorkFlowState:
# #     prompt = """You are Morgan from GrowthPartners. Say: 'Hello, this is Morgan from GrowthPartners. Do you have a few minutes to chat about how we might help your business?'"""
# #     response = llm.invoke([HumanMessage(content=prompt)]).content
# #     state["messages"].append(AIMessage(content=response))
# #     state["current_node"] = "introduction"
# #     return state


# # graph = StateGraph(WorkFlowState)
# # graph.add_node("chat_node", chat_node)
# # graph.add_edge(START, "chat_node")
# # graph.add_edge("chat_node", END)
# # compiled_graph = graph.compile()

# # output = compiled_graph.invoke({"question": "What is the capital of India?"})
# # print(output)

# # Create the conversation graph
# graph_builder = StateGraph(WorkFlowState)
# graph_builder.add_node("chatbot", chatbot_node)
# graph_builder.add_edge(START, "chatbot")
# graph_builder.add_edge("chatbot", END)
# graph = graph_builder.compile()


# def main():
#     state = {"messages": []}

#     # Initial greeting from Morgan
#     print("Morgan: Hello, this is Morgan from GrowthPartners. Are you Tejas?")

#     while True:
#         user_input = input("You: ")
#         if user_input.lower() in ["exit", "quit", "bye"]:
#             print("Morgan: Goodbye!")
#             break

#         # Add human message to state and process via graph
#         state["messages"].append(HumanMessage(content=user_input))
#         state = graph.invoke(state)

#         # Print Morgan's latest reply
#         last_reply = state["messages"][-1].content
#         print(f"Morgan: {last_reply}")


# if __name__ == "__main__":
#     main()

from typing import TypedDict, Annotated, Dict, List
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from dotenv import load_dotenv
import json
import os
import operator

# Load environment variables
load_dotenv()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("No Gemini API key found.")
    exit(0)

# Define the workflow JSON (your provided JSON)
workflow_json = {
    "name": "Lead Qualification Agent",
    "nodes": [
        {
            "name": "introduction",
            "type": "conversation",
            "isStart": True,
            "metadata": {"position": {"x": -400, "y": -100}},
            "prompt": "You are Morgan from GrowthPartners. Start with: 'Hello, this is Morgan from GrowthPartners. We help businesses improve their operational efficiency through custom software solutions. Do you have a few minutes to chat about how we might be able to help your business?' Use a friendly, consultative tone.",
            "messagePlan": {
                "firstMessage": "Hello, this is Morgan from GrowthPartners. Do you have a few minutes to chat about how we might be able to help your business?"
            },
        },
        {
            "name": "need_discovery",
            "type": "conversation",
            "metadata": {"position": {"x": 122.06055576907863, "y": 370.339156111954}},
            "prompt": "Conduct need discovery by asking about: 1) Their business and industry, 2) Current systems/processes they use, 3) Biggest challenges with current approach, 4) How challenges affect operations/bottom line, 5) Previous solutions tried. Ask one question at a time, listen actively, and acknowledge their responses. Keep responses under 30 words unless providing valuable information.",
            "variableExtractionPlan": {
                "output": [
                    {
                        "type": "string",
                        "title": "industry",
                        "description": "the user's industry or business type",
                    },
                    {
                        "type": "string",
                        "title": "company_size",
                        "description": "approximate number of employees or company size indicators",
                    },
                    {
                        "type": "string",
                        "title": "pain_points",
                        "description": "main business challenges or pain points mentioned",
                    },
                    {
                        "type": "string",
                        "title": "current_systems",
                        "description": "current systems or processes they use",
                    },
                ]
            },
        },
        {
            "name": "solution_alignment",
            "type": "conversation",
            "metadata": {"position": {"x": 125.63713417374936, "y": 905.3346543965437}},
            "prompt": "Based on their pain points ({{pain_points}}) and industry ({{industry}}), highlight relevant GrowthPartners capabilities. Mention specific solutions: OperationsOS for workflow automation, InsightAnalytics for data analysis, or CustomerConnect for client relationship management. Share a relevant success story from a similar company. Explain key differentiators like customization, implementation support, and integration capabilities. Be brief.",
        },
        {
            "name": "qualification_assessment",
            "type": "conversation",
            "metadata": {"position": {"x": 126.06167068192559, "y": 1470.257255047713}},
            "prompt": "Assess qualification by asking about: 1) Timeline for implementing a solution, 2) Budget allocation for this area, 3) Who else would be involved in evaluation, 4) How they would measure success. Listen for indicators that they meet our ideal customer profile: 50+ employees, $5M+ revenue, growth challenges, and willingness to invest in process improvement.\n\nExtract variables as users provide additional information",
            "variableExtractionPlan": {
                "output": [
                    {
                        "type": "string",
                        "title": "timeline",
                        "description": "their timeline for implementing a solution",
                    },
                    {
                        "type": "string",
                        "title": "budget_status",
                        "description": "information about budget allocation or financial capacity",
                    },
                    {
                        "type": "string",
                        "title": "decision_makers",
                        "description": "who else is involved in the decision process",
                    },
                    {
                        "type": "string",
                        "title": "success_criteria",
                        "description": "how they would measure success of a solution",
                    },
                ]
            },
        },
        {
            "name": "qualified_handoff",
            "type": "conversation",
            "metadata": {"position": {"x": 9.720369487897784, "y": 2193.2384478593317}},
            "prompt": "For qualified users, say: 'Based on our conversation, I think it would be valuable to have you speak with [appropriate sales representative], who specializes in [relevant area]. They can provide a more tailored overview of how we could help with [specific challenges mentioned]. Would you be available for a 30-minute call this week?' Suggest specific times and get their contact information.",
            "variableExtractionPlan": {
                "output": [
                    {
                        "type": "string",
                        "title": "contact_email",
                        "description": "user's email address",
                    },
                    {
                        "type": "string",
                        "title": "preferred_meeting_time",
                        "description": "their preferred time for the sales meeting",
                    },
                ]
            },
        },
        {
            "name": "nurture_prospect",
            "type": "conversation",
            "metadata": {"position": {"x": -604.7161537968582, "y": 2059.055679472908}},
            "prompt": "For users needing nurturing, say: 'It sounds like the timing might not be ideal right now. Would it be helpful if I sent you some information about how we've helped similar businesses in your industry? Then perhaps we could reconnect in [appropriate timeframe].' Get their email and set expectations for follow-up.",
            "variableExtractionPlan": {
                "output": [
                    {
                        "type": "string",
                        "title": "contact_email",
                        "description": "users's email address for nurturing materials",
                    },
                    {
                        "type": "string",
                        "title": "follow_up_timeframe",
                        "description": "when they'd like to be contacted again",
                    },
                ]
            },
        },
        {
            "name": "unqualified_closure",
            "type": "conversation",
            "metadata": {
                "position": {"x": 1000.7843424930643, "y": 2395.0470402241995}
            },
            "prompt": "For unqualified leads, say: 'Based on what you've shared, it sounds like our solutions might not be the best fit for your current needs. We typically work best with companies that [mention relevant ideal customer criteria]. To be respectful of your time, I won't suggest moving forward, but if your situation changes, especially regarding [qualifying factor], please reach out.' Be honest but respectful.",
        },
        {
            "name": "reschedule_call",
            "type": "conversation",
            "metadata": {
                "position": {"x": -885.4347033091486, "y": 367.29340651463184}
            },
            "prompt": "If they're too busy now, say: 'I understand you're pressed for time. Would it be better to schedule a specific time for us to talk? I'd be happy to follow up when timing is better for you.' Get their preferred contact method and timing, then schedule the follow-up.",
            "variableExtractionPlan": {
                "output": [
                    {
                        "type": "string",
                        "title": "callback_time",
                        "description": "when they prefer to be called back",
                    },
                    {
                        "type": "string",
                        "title": "contact_preference",
                        "description": "their preferred contact method",
                    },
                ]
            },
        },
        {
            "name": "node_1748494069554",
            "type": "conversation",
            "metadata": {"position": {"x": 855.7693700589409, "y": 4.569833689848679}},
            "prompt": "Confirm that user wants to speak to a human, and ask them what they would like to speak about.",
            "globalNodePlan": {
                "enabled": True,
                "enterCondition": "User wants to speak to a human",
            },
        },
        {
            "name": "Transfer Call",
            "type": "tool",
            "metadata": {"position": {"x": 855.274797496511, "y": 338.4326280229033}},
            "tool": {
                "type": "transferCall",
                "function": {
                    "name": "untitled_tool",
                    "parameters": {"type": "object", "required": [], "properties": {}},
                },
                "destinations": [],
            },
        },
        {
            "name": "hangup_1748495933394",
            "type": "tool",
            "metadata": {"position": {"x": -931.1203356839779, "y": 2889.877554343056}},
            "tool": {
                "type": "endCall",
                "function": {
                    "name": "untitled_tool",
                    "parameters": {"type": "object", "required": [], "properties": {}},
                },
                "messages": [
                    {
                        "type": "request-start",
                        "content": "Thank you for taking the time to chat today. Have a great day!",
                        "blocking": True,
                    }
                ],
            },
        },
    ],
    "edges": [
        {
            "from": "introduction",
            "to": "need_discovery",
            "condition": {
                "type": "ai",
                "prompt": "User agreed to chat and shows interest in learning more",
            },
        },
        {
            "from": "introduction",
            "to": "reschedule_call",
            "condition": {
                "type": "ai",
                "prompt": "User said they're too busy right now but seems potentially interested",
            },
        },
        {
            "from": "introduction",
            "to": "hangup_1748495933394",
            "condition": {
                "type": "ai",
                "prompt": "User was not interested or wants to end the call",
            },
        },
        {
            "from": "need_discovery",
            "to": "solution_alignment",
            "condition": {
                "type": "ai",
                "prompt": "Sufficient information gathered about their business, industry, pain points, and current systems",
            },
        },
        {
            "from": "solution_alignment",
            "to": "qualification_assessment",
            "condition": {
                "type": "ai",
                "prompt": "User showed interest in the solutions presented and wants to learn more",
            },
        },
        {
            "from": "qualification_assessment",
            "to": "qualified_handoff",
            "condition": {
                "type": "ai",
                "prompt": "User met qualification criteria: has timeline within 3-6 months, budget capacity, decision authority or influence, and clear need for our solutions",
            },
        },
        {
            "from": "qualification_assessment",
            "to": "nurture_prospect",
            "condition": {
                "type": "ai",
                "prompt": "User has potential but timing isn't right, budget unclear, or needs more information before moving forward",
            },
        },
        {
            "from": "qualification_assessment",
            "to": "unqualified_closure",
            "condition": {
                "type": "ai",
                "prompt": "User didn't meet ideal customer profile (too small, no budget, no authority, no clear need, or very long timeline)",
            },
        },
        {
            "from": "reschedule_call",
            "to": "hangup_1748495933394",
            "condition": {
                "type": "ai",
                "prompt": "Callback time and contact information obtained, or user decides not to reschedule",
            },
        },
        {
            "from": "qualified_handoff",
            "to": "hangup_1748495933394",
            "condition": {
                "type": "ai",
                "prompt": "Meeting scheduled and contact information obtained",
            },
        },
        {
            "from": "nurture_prospect",
            "to": "hangup_1748495933394",
            "condition": {
                "type": "ai",
                "prompt": "Email obtained and follow-up expectations set",
            },
        },
        {
            "from": "unqualified_closure",
            "to": "hangup_1748495933394",
            "condition": {"type": "ai", "prompt": "User responded or acknowledged"},
        },
        {
            "from": "node_1748494069554",
            "to": "Transfer Call",
            "condition": {"type": "ai", "prompt": "User confirmed"},
        },
    ],
    "globalPrompt": "",
}


# Define Pydantic models for variable extraction
class VariableSchema(BaseModel):
    class Config:
        extra = "allow"  # Allow extra fields dynamically


def create_variable_schema(plan: Dict) -> type:
    """Dynamically create a Pydantic model from variableExtractionPlan."""
    fields = {item["title"]: (str, ...) for item in plan.get("output", [])}
    return type("DynamicSchema", (VariableSchema,), {"__annotations__": fields})


# Define state schema
class WorkFlowState(TypedDict):
    messages: Annotated[List[HumanMessage | AIMessage], operator.add]
    variables: Dict[str, str]
    current_node: str


# Initialize LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GEMINI_API_KEY)


# Node function factory
def create_conversation_node(node: Dict):
    """Create a conversation node function."""

    def node_fn(state: WorkFlowState) -> WorkFlowState:
        # Prepare prompt with variables and history
        prompt_template = node["prompt"]
        variables = {
            k: v for k, v in state["variables"].items() if k in prompt_template
        }
        prompt = ChatPromptTemplate.from_messages(
            [("system", prompt_template), *state["messages"]]
        )

        # Handle first message if specified
        if (
            "messagePlan" in node
            and "firstMessage" in node["messagePlan"]
            and not state["messages"]
        ):
            response = AIMessage(content=node["messagePlan"]["firstMessage"])
        else:
            response = llm.invoke(prompt.format(**variables))

        # Extract variables if plan exists
        if "variableExtractionPlan" in node:
            schema = create_variable_schema(node["variableExtractionPlan"])
            extraction_prompt = ChatPromptTemplate.from_template(
                "Extract variables from this response: {response}\nSchema: {schema}"
            )
            extracted = llm.with_structured_output(schema).invoke(
                {
                    "response": response.content,
                    "schema": str(node["variableExtractionPlan"]["output"]),
                }
            )
            state["variables"].update(extracted.dict())

        state["messages"].append(response)
        state["current_node"] = node["name"]
        return state

    return node_fn


def create_tool_node(node: Dict):
    """Create a tool node function."""

    def tool_fn(state: WorkFlowState) -> WorkFlowState:
        tool_type = node["tool"]["type"]
        if tool_type == "endCall":
            message = node["tool"]["messages"][0]["content"]
            state["messages"].append(AIMessage(content=message))
            state["current_node"] = node["name"]
        elif tool_type == "transferCall":
            state["messages"].append(
                AIMessage(content="Transferring call to a specialist...")
            )
            state["current_node"] = node["name"]
        elif tool_type == "apiRequest":
            state["messages"].append(AIMessage(content="Making API request..."))
            state["current_node"] = node["name"]
        return state

    return tool_fn


# Build the graph
graph_builder = StateGraph(WorkFlowState)

# Add nodes
for node in workflow_json["nodes"]:
    if node["type"] == "conversation":
        graph_builder.add_node(node["name"], create_conversation_node(node))
    elif node["type"] == "tool":
        graph_builder.add_node(node["name"], create_tool_node(node))

# Add edges with unique route functions
# Add edges with unique route functions
for idx, edge in enumerate(workflow_json["edges"]):

    def create_route_fn(edge_prompt: str, edge_id: str):
        def route_fn(state: WorkFlowState):
            condition_prompt = ChatPromptTemplate.from_template(
                f"Based on the conversation: {{messages}}\nDoes this match: {edge_prompt}?\nAnswer 'yes' or 'no'."
            )
            response = llm.invoke(
                condition_prompt.format(messages=[m.content for m in state["messages"]])
            )
            return (
                edge["to"]
                if "yes" in response.content.lower()
                else state["current_node"]
            )

        route_fn.__name__ = f"route_fn_{edge_id}"  # Unique name for each route function
        return route_fn

    # Use a unique identifier for each edge
    edge_id = f"{edge['from']}_to_{edge['to']}_{idx}"
    graph_builder.add_conditional_edges(
        edge["from"],
        create_route_fn(edge["condition"]["prompt"], edge_id),
        {
            edge["to"]: edge["to"],
            "stay": edge["from"],
        },  # Stay at current node if no match
    )


# Handle global node (node_1748494069554) for human transfer
def global_route_fn(state: WorkFlowState):
    condition_prompt = ChatPromptTemplate.from_template(
        "Based on the conversation: {messages}\nDoes this match: User wants to speak to a human?\nAnswer 'yes' or 'no'."
    )
    response = llm.invoke(
        condition_prompt.format(messages=[m.content for m in state["messages"]])
    )
    return (
        "node_1748494069554"
        if "yes" in response.content.lower()
        else state["current_node"]
    )


# Add global conditional edge for all nodes except tools and itself
for node in workflow_json["nodes"]:
    if node["name"] not in [
        "node_1748494069554",
        "Transfer Call",
        "hangup_1748495933394",
    ]:
        graph_builder.add_conditional_edges(
            node["name"],
            global_route_fn,
            {"node_1748494069554": "node_1748494069554", "stay": node["name"]},
        )

# Set entry point
start_node = next(
    node["name"] for node in workflow_json["nodes"] if node.get("isStart", False)
)
graph_builder.add_edge(START, start_node)

# Compile graph
graph = graph_builder.compile()


# Console-based frontend
def main():
    state = {"messages": [], "variables": {}, "current_node": start_node}
    print(f"Morgan: {workflow_json['nodes'][0]['messagePlan']['firstMessage']}")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit", "bye"]:
            print("Morgan: Goodbye!")
            break

        # Add user input to state
        state["messages"].append(HumanMessage(content=user_input))

        # Invoke graph
        state = graph.invoke(state)

        # Print current node and response
        print(f"[Current Node: {state['current_node']}]")
        print(f"Morgan: {state['messages'][-1].content}")

        # Print extracted variables
        if state["variables"]:
            print(f"[Extracted Variables: {state['variables']}]")

        # Exit if at end node
        if state["current_node"] in ["hangup_1748495933394", "Transfer Call"]:
            break


if __name__ == "__main__":
    main()
