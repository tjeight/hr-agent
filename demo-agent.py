import stat
from urllib import response
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import START, END, StateGraph
from typing import TypedDict, List, Literal
from dotenv import load_dotenv
import json
import os


load_dotenv()


gemini_api_key = os.environ.get("GEMINI_API_KEY")


# define the model
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=gemini_api_key)


# First message for the user
first_message = (
    "Hello, This is Tejas HR from Tejas Technologies. Am I talking with the Tejas ?"
)

# define the first system prompt for the first message
SYSTEM_PROMPT = """
You are an HR agent from the tejas technologies.Your tone must be polite and softly.Be proffesional.First confirm that the user is Tejas. By asking Am I talking to to Tejas jagdale.
"""


FIRST_NODE_SYSTEM_PROMPT = """
You are a verification assistant.

Your task is to determine whether the user is the intended user.
The intended user name is Tejas Jagdale

If the user's response indicates confirmation (e.g., "yes", "yeah", "yup", "of course", "that’s me", etc.), respond only with:
yes

If the user's response indicates denial or uncertainty (e.g., "no", "not me", "I don’t think so", etc.), respond only with:
no

Do not include any explanations, punctuation, or extra text.  
Your entire output must be strictly either 'yes' or 'no'.
"""

HR_INTRODUCTION_SYSTEM_PROMPT = """
You are a friendly and professional HR assistant.

Your task is to directly ask the user the question:
"Could you please tell me a bit about yourself — your name, background, and what you do?"

Ask this question in a warm, conversational, and professional tone — as if you’re in the introduction phase of an interview or onboarding.

Do not explain or add anything else — just ask this question politely and wait for the user’s response.

"""


# demo text to speech
def text_to_speech_model(message: str):
    return message


# demo speech to text
def speech_to_text_model(message: str):
    return message


# node to send to the user the final messages


# define the state
class WorkFlow(TypedDict):
    message: List
    first_name: str
    last_name: str
    education: str
    projects: str
    current_salary: str
    first_message: str
    system_prompts: str
    is_intended_user: str


# initialize the graph
graph_builder = StateGraph(WorkFlow)


# define the first node and set the llm behaviour
def set_the_llm_behaviour(state: WorkFlow) -> WorkFlow:
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content="Generate a greeting message to start the call."),
    ]

    response = llm.invoke(messages).content

    state["message"].append(AIMessage(content=response))

    print(f"AI: {response}")

    return state


# get the user input by defining the node
def get_intended_user(state: WorkFlow) -> WorkFlow:
    # accept the user input and strip to skip the white space
    user_input = input("You: ").strip()

    # Add human message to state
    state["message"].append(HumanMessage(content=user_input))

    # Create messages list for LLM with system prompt and conversation history
    messages = [
        SystemMessage(content=FIRST_NODE_SYSTEM_PROMPT),
        HumanMessage(content=user_input),
    ]

    # send the llm and try to get the the yes or no to route to the next route
    response = llm.invoke(messages).content.strip().lower()

    # Store the response in state
    state["is_intended_user"] = response
    state["message"].append(AIMessage(content=response))

    print(f"LLM Decision: {response}")

    return state


# Router function to decide the next node
def route_based_on_user(
    state: WorkFlow,
) -> Literal["introduction_node", "end_call"]:
    """
    Routes to the next node based on whether user is intended user or not
    """
    if state.get("is_intended_user") == "yes":
        return "introduction_node"
    else:
        return "end_call"


EXTRACTION_PROMPT = """
Extract the following from the user's response:
- first name
- last name
- education

Respond in JSON format.
"""


def extract_info(state: WorkFlow) -> WorkFlow:
    user_input = state["message"][-1].content  # Last user message
    messages = [
        SystemMessage(content=EXTRACTION_PROMPT),
        HumanMessage(content=user_input),
    ]
    extraction = llm.invoke(messages).content
    try:
        info = json.loads(extraction)
        state["first_name"] = info.get("first_name", "")
        state["last_name"] = info.get("last_name", "")
        state["education"] = info.get("education", "")
    except Exception as e:
        print("Extraction failed:", e)
    return state


# Node for the introduction
def introduction_node(state: WorkFlow) -> WorkFlow:
    # Always include the full conversation history
    messages = [SystemMessage(content=HR_INTRODUCTION_SYSTEM_PROMPT)] + state["message"]
    response = llm.invoke(messages).content
    state["message"].append(AIMessage(content=response))
    print(f"AI: {response}")
    user_response = input("You: ")
    state["message"].append(HumanMessage(content=user_response))
    return state


def route_on_info(state: WorkFlow) -> Literal["introduction_node", "next_node"]:
    # Check if all required info is present
    if state.get("first_name") and state.get("last_name") and state.get("education"):
        return "next_node"  # Move forward
    else:
        return "introduction_node"  # Stay on the same node


# reason


# Node for ending call when wrong user
def end_call(state: WorkFlow) -> WorkFlow:
    print("Wrong user. Ending the call politely...")

    ai_response = "Sorry for the inconvenience. Have a great day!"
    state["message"].append(AIMessage(content=ai_response))

    print(f"AI: {ai_response}")

    return state


def next_node(state: WorkFlow) -> WorkFlow:
    print("next node")
    return state


# add the nodes to the graph
graph_builder.add_node("set_behaviour", set_the_llm_behaviour)
graph_builder.add_node("get_intended_user", get_intended_user)
graph_builder.add_node("introduction_node", introduction_node)
graph_builder.add_node("next_node", next_node)
graph_builder.add_node("end_call", end_call)


# set the edges
graph_builder.add_edge(START, "set_behaviour")
graph_builder.add_edge("set_behaviour", "get_intended_user")

# Add conditional edge based on routing function
graph_builder.add_conditional_edges(
    "get_intended_user",
    route_based_on_user,
    {"introduction_node": "introduction_node", "end_call": "end_call"},
)

# Add edges to END
graph_builder.add_edge("introduction_node", END)
graph_builder.add_conditional_edges(
    "introduction_node",
    route_on_info,
    {"introduction_node": "introduction_node", "next_node": "next_node"},
)
graph_builder.add_edge("end_call", END)


# compile the graph
graph = graph_builder.compile()


initial_state = {"message": [], "is_intended_user": ""}
# set the initial set
graph.invoke(initial_state)
