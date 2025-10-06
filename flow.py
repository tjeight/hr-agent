import os
import json
from typing import TypedDict, List, Literal
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import START, END, StateGraph

# Load environment variables
load_dotenv()

# Initialize the model
gemini_api_key = os.environ.get("GEMINI_API_KEY")
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=gemini_api_key)


# ==================== STATE DEFINITION ====================
class WorkFlow(TypedDict):
    message: List
    first_name: str
    last_name: str
    is_intended_user: str
    # Introduction fields
    current_role: str
    experience_years: str
    key_skills: str
    # Need discovery fields
    industry: str
    company_size: str
    pain_points: str
    current_systems: str


# ==================== SYSTEM PROMPTS ====================
INITIAL_GREETING_PROMPT = """
You are an HR agent from Tejas Technologies conducting a professional phone interview.
Your tone must be polite, soft, and professional.
Generate a greeting message asking if you're speaking with Tejas Jagdale.
Keep it brief and professional.
"""

USER_CONFIRMATION_PROMPT = """
Determine whether the user confirmed they are the intended person (Tejas Jagdale).
If they say yes, affirmative, or anything that means they are the intended user: respond with only "yes"
If they say no, negative, or they are not the intended user: respond with only "no"
Only respond with 'yes' or 'no', nothing else.

User response: {user_response}
"""

INTRODUCTION_PROMPT = """
You are an HR agent from Tejas Technologies.
Ask the candidate to introduce themselves briefly, including their current role, experience, and key skills.
Keep your tone polite and professional. Keep it under 30 words.
"""

CHECK_COMPLETION_PROMPT = """
You are evaluating if sufficient information has been gathered for the current conversation objective.

REQUIRED INFORMATION:
{required_info}

CONVERSATION HISTORY:
{conversation_history}

LATEST USER RESPONSE:
{latest_response}

EVALUATION RULES:
- If all required information is clearly provided: respond "COMPLETE"
- If information is missing or unclear: respond "INCOMPLETE: [specific follow-up question]"
- If user is evasive or conversation is circular (same question 3+ times): respond "COMPLETE"
- Keep follow-up questions under 30 words

Response format:
- "COMPLETE" - if sufficient info gathered or should move on
- "INCOMPLETE: [your question]" - if legitimate info still needed
"""

EXTRACTION_PROMPT = """
Extract the following variables from the conversation history.

VARIABLES TO EXTRACT:
{variables_config}

CONVERSATION HISTORY:
{conversation_history}

Return ONLY valid JSON with these exact keys: {variable_keys}

If information is not mentioned or unclear, use "Not provided" as the value.
Example format:
{{
    "key1": "value1",
    "key2": "Not provided"
}}
"""


# ==================== NODE CONFIGURATIONS ====================
INTRODUCTION_CONFIG = {
    "name": "introduction",
    "type": "conversation",
    "prompt": "Ask the candidate to introduce themselves including: 1) Current role, 2) Years of experience, 3) Key technical skills. Ask naturally and listen actively. Keep responses under 30 words.",
    "required_info": "current role, years of experience, key technical skills",
    "variableExtractionPlan": {
        "output": [
            {
                "type": "string",
                "title": "current_role",
                "description": "the candidate's current or most recent job title/position",
            },
            {
                "type": "string",
                "title": "experience_years",
                "description": "total years of professional experience",
            },
            {
                "type": "string",
                "title": "key_skills",
                "description": "main technical skills or expertise areas mentioned",
            },
        ]
    },
}

NEED_DISCOVERY_CONFIG = {
    "name": "need_discovery",
    "type": "conversation",
    "prompt": "Conduct need discovery by asking about: 1) Their business and industry, 2) Current systems/processes they use, 3) Biggest challenges with current approach, 4) How challenges affect operations/bottom line, 5) Previous solutions tried. Ask one question at a time, listen actively, and acknowledge their responses. Keep responses under 30 words unless providing valuable information.",
    "required_info": "industry/business type, company size, pain points/challenges, current systems used",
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
}


# ==================== UTILITY FUNCTIONS ====================
def extract_json_from_text(text: str) -> dict:
    """Extract JSON object from LLM response text"""
    try:
        json_start = text.find("{")
        json_end = text.rfind("}") + 1
        if json_start != -1 and json_end > json_start:
            json_str = text[json_start:json_end]
            return json.loads(json_str)
    except (json.JSONDecodeError, ValueError) as e:
        print(f"[Error] JSON parsing failed: {e}")
    return {}


def build_conversation_history(messages: List) -> str:
    """Build a readable conversation history from message list"""
    history = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            history.append(f"User: {msg.content}")
        elif isinstance(msg, AIMessage):
            history.append(f"AI: {msg.content}")
    return "\n".join(history)


# ==================== NODE FUNCTIONS ====================
def initial_greeting_node(state: WorkFlow) -> WorkFlow:
    """First node - greet user and ask for confirmation"""
    print("\n[Node: Initial Greeting]")

    messages = [
        SystemMessage(content=INITIAL_GREETING_PROMPT),
        HumanMessage(content="Generate the greeting message."),
    ]

    response = llm.invoke(messages).content
    print(f"AI: {response}")

    state["message"].append(AIMessage(content=response))

    return state


def user_confirmation_node(state: WorkFlow) -> WorkFlow:
    """Get user confirmation and validate"""
    print("\n[Node: User Confirmation]")

    user_input = input("You: ").strip()
    state["message"].append(HumanMessage(content=user_input))

    # Check if user confirmed
    confirmation_prompt = USER_CONFIRMATION_PROMPT.format(user_response=user_input)
    messages = [SystemMessage(content=confirmation_prompt)]

    response = llm.invoke(messages).content.strip().lower()
    state["is_intended_user"] = response

    print(f"[Debug] User confirmation: {response}")

    return state


def route_after_confirmation(state: WorkFlow) -> Literal["introduction", "end_call"]:
    """Route based on user confirmation"""
    if state.get("is_intended_user") == "yes":
        return "introduction"
    else:
        return "end_call"


def execute_conversation_node(node_config: dict, state: WorkFlow) -> WorkFlow:
    """
    Generic function to execute any conversation node based on JSON configuration
    """
    node_name = node_config["name"]
    node_prompt = node_config["prompt"]
    required_info = node_config["required_info"]
    variables_to_extract = node_config["variableExtractionPlan"]["output"]

    print(f"\n[Node: {node_name}]")

    # Initial question
    system_prompt = f"{node_prompt}\n\nStart the conversation naturally."
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content="Begin this conversation section."),
    ]

    ai_response = llm.invoke(messages).content
    print(f"AI: {ai_response}")
    state["message"].append(AIMessage(content=ai_response))

    # Conversation loop
    while True:
        # Get user input
        user_input = input("You: ").strip()
        state["message"].append(HumanMessage(content=user_input))

        # Build conversation context
        conversation_history = build_conversation_history(state["message"])

        # Check if we have enough information
        check_prompt = CHECK_COMPLETION_PROMPT.format(
            required_info=required_info,
            conversation_history=conversation_history,
            latest_response=user_input,
        )

        check_messages = [SystemMessage(content=check_prompt)]
        completion_check = llm.invoke(check_messages).content.strip()

        print(f"[Debug] Completion check: {completion_check}")

        if completion_check.startswith("COMPLETE"):
            print(f"[System] {node_name} complete!")import os
import json
from typing import TypedDict, List, Literal
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import START, END, StateGraph

# Load environment variables
load_dotenv()

# Initialize the model
gemini_api_key = os.environ.get("GEMINI_API_KEY")
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=gemini_api_key)


# ==================== STATE DEFINITION ====================
class WorkFlow(TypedDict):
    message: List
    first_name: str
    last_name: str
    is_intended_user: str
    # Introduction fields
    current_role: str
    experience_years: str
    key_skills: str
    # Need discovery fields
    industry: str
    company_size: str
    pain_points: str
    current_systems: str


# ==================== SYSTEM PROMPTS ====================
INITIAL_GREETING_PROMPT = """
You are an HR agent from Tejas Technologies conducting a professional phone interview.
Your tone must be polite, soft, and professional.
Generate a greeting message asking if you're speaking with Tejas Jagdale.
Keep it brief and professional.
"""

USER_CONFIRMATION_PROMPT = """
Determine whether the user confirmed they are the intended person (Tejas Jagdale).
If they say yes, affirmative, or anything that means they are the intended user: respond with only "yes"
If they say no, negative, or they are not the intended user: respond with only "no"
Only respond with 'yes' or 'no', nothing else.

User response: {user_response}
"""

INTRODUCTION_PROMPT = """
You are an HR agent from Tejas Technologies.
Ask the candidate to introduce themselves briefly, including their current role, experience, and key skills.
Keep your tone polite and professional. Keep it under 30 words.
"""

CHECK_COMPLETION_PROMPT = """
You are evaluating if sufficient information has been gathered for the current conversation objective.

REQUIRED INFORMATION:
{required_info}

CONVERSATION HISTORY:
{conversation_history}

LATEST USER RESPONSE:
{latest_response}

EVALUATION RULES:
- If all required information is clearly provided: respond "COMPLETE"
- If information is missing or unclear: respond "INCOMPLETE: [specific follow-up question]"
- If user is evasive or conversation is circular (same question 3+ times): respond "COMPLETE"
- Keep follow-up questions under 30 words

Response format:
- "COMPLETE" - if sufficient info gathered or should move on
- "INCOMPLETE: [your question]" - if legitimate info still needed
"""

EXTRACTION_PROMPT = """
Extract the following variables from the conversation history.

VARIABLES TO EXTRACT:
{variables_config}

CONVERSATION HISTORY:
{conversation_history}

Return ONLY valid JSON with these exact keys: {variable_keys}

If information is not mentioned or unclear, use "Not provided" as the value.
Example format:
{{
    "key1": "value1",
    "key2": "Not provided"
}}
"""


# ==================== NODE CONFIGURATIONS ====================
INTRODUCTION_CONFIG = {
    "name": "introduction",
    "type": "conversation",
    "prompt": "Ask the candidate to introduce themselves including: 1) Current role, 2) Years of experience, 3) Key technical skills. Ask naturally and listen actively. Keep responses under 30 words.",
    "required_info": "current role, years of experience, key technical skills",
    "variableExtractionPlan": {
        "output": [
            {
                "type": "string",
                "title": "current_role",
                "description": "the candidate's current or most recent job title/position"
            },
            {
                "type": "string",
                "title": "experience_years",
                "description": "total years of professional experience"
            },
            {
                "type": "string",
                "title": "key_skills",
                "description": "main technical skills or expertise areas mentioned"
            }
        ]
    }
}

NEED_DISCOVERY_CONFIG = {
    "name": "need_discovery",
    "type": "conversation",
    "prompt": "Conduct need discovery by asking about: 1) Their business and industry, 2) Current systems/processes they use, 3) Biggest challenges with current approach, 4) How challenges affect operations/bottom line, 5) Previous solutions tried. Ask one question at a time, listen actively, and acknowledge their responses. Keep responses under 30 words unless providing valuable information.",
    "required_info": "industry/business type, company size, pain points/challenges, current systems used",
    "variableExtractionPlan": {
        "output": [
            {
                "type": "string",
                "title": "industry",
                "description": "the user's industry or business type"
            },
            {
                "type": "string",
                "title": "company_size",
                "description": "approximate number of employees or company size indicators"
            },
            {
                "type": "string",
                "title": "pain_points",
                "description": "main business challenges or pain points mentioned"
            },
            {
                "type": "string",
                "title": "current_systems",
                "description": "current systems or processes they use"
            }
        ]
    }
}


# ==================== UTILITY FUNCTIONS ====================
def extract_json_from_text(text: str) -> dict:
    """Extract JSON object from LLM response text"""
    try:
        json_start = text.find('{')
        json_end = text.rfind('}') + 1
        if json_start != -1 and json_end > json_start:
            json_str = text[json_start:json_end]
            return json.loads(json_str)
    except (json.JSONDecodeError, ValueError) as e:
        print(f"[Error] JSON parsing failed: {e}")
    return {}


def build_conversation_history(messages: List) -> str:
    """Build a readable conversation history from message list"""
    history = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            history.append(f"User: {msg.content}")
        elif isinstance(msg, AIMessage):
            history.append(f"AI: {msg.content}")
    return "\n".join(history)


# ==================== NODE FUNCTIONS ====================
def initial_greeting_node(state: WorkFlow) -> WorkFlow:
    """First node - greet user and ask for confirmation"""
    print("\n[Node: Initial Greeting]")
    
    messages = [
        SystemMessage(content=INITIAL_GREETING_PROMPT),
        HumanMessage(content="Generate the greeting message.")
    ]
    
    response = llm.invoke(messages).content
    print(f"AI: {response}")
    
    state["message"].append(AIMessage(content=response))
    
    return state


def user_confirmation_node(state: WorkFlow) -> WorkFlow:
    """Get user confirmation and validate"""
    print("\n[Node: User Confirmation]")
    
    user_input = input("You: ").strip()
    state["message"].append(HumanMessage(content=user_input))
    
    # Check if user confirmed
    confirmation_prompt = USER_CONFIRMATION_PROMPT.format(user_response=user_input)
    messages = [SystemMessage(content=confirmation_prompt)]
    
    response = llm.invoke(messages).content.strip().lower()
    state["is_intended_user"] = response
    
    print(f"[Debug] User confirmation: {response}")
    
    return state


def route_after_confirmation(state: WorkFlow) -> Literal["introduction", "end_call"]:
    """Route based on user confirmation"""
    if state.get("is_intended_user") == "yes":
        return "introduction"
    else:
        return "end_call"


def execute_conversation_node(node_config: dict, state: WorkFlow) -> WorkFlow:
    """
    Generic function to execute any conversation node based on JSON configuration
    """
    node_name = node_config["name"]
    node_prompt = node_config["prompt"]
    required_info = node_config["required_info"]
    variables_to_extract = node_config["variableExtractionPlan"]["output"]
    
    print(f"\n[Node: {node_name}]")
    
    # Initial question
    system_prompt = f"{node_prompt}\n\nStart the conversation naturally."
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content="Begin this conversation section.")
    ]
    
    ai_response = llm.invoke(messages).content
    print(f"AI: {ai_response}")
    state["message"].append(AIMessage(content=ai_response))
    
    # Conversation loop
    while True:
        # Get user input
        user_input = input("You: ").strip()
        state["message"].append(HumanMessage(content=user_input))
        
        # Build conversation context
        conversation_history = build_conversation_history(state["message"])
        
        # Check if we have enough information
        check_prompt = CHECK_COMPLETION_PROMPT.format(
            required_info=required_info,
            conversation_history=conversation_history,
            latest_response=user_input
        )
        
        check_messages = [SystemMessage(content=check_prompt)]
        completion_check = llm.invoke(check_messages).content.strip()
        
        print(f"[Debug] Completion check: {completion_check}")
        
        if completion_check.startswith("COMPLETE"):
            print(f"[System] {node_name} complete!")
            break
        elif completion_check.startswith("INCOMPLETE"):
            follow_up = completion_check.replace("INCOMPLETE:", "").strip()
            print(f"AI: {follow_up}")
            state["message"].append(AIMessage(content=follow_up))
        else:
            # Unexpected response, move forward
            print("[System] Moving to extraction...")
            break
    
    # Extract variables
    print(f"\n[Extracting variables for {node_name}...]")
    
    conversation_history = build_conversation_history(state["message"])
    variable_keys = [var['title'] for var in variables_to_extract]
    
    extraction_prompt = EXTRACTION_PROMPT.format(
        variables_config=json.dumps(variables_to_extract, indent=2),
        conversation_history=conversation_history,
        variable_keys=json.dumps(variable_keys)
    )
    
    extraction_messages = [SystemMessage(content=extraction_prompt)]
    extracted_data = llm.invoke(extraction_messages).content
    
    print(f"[Debug] Raw extraction: {extracted_data}")
    
    # Parse and store
    extracted_vars = extract_json_from_text(extracted_data)
    for var_config in variables_to_extract:
        var_name = var_config['title']
        if var_name in extracted_vars:
            state[var_name] = extracted_vars[var_name]
            print(f"[Stored] {var_name}: {extracted_vars[var_name]}")
    
    return state


def introduction_node(state: WorkFlow) -> WorkFlow:
    """Introduction conversation node"""
    return execute_conversation_node(INTRODUCTION_CONFIG, state)


def need_discovery_node(state: WorkFlow) -> WorkFlow:
    """Need discovery conversation node"""
    return execute_conversation_node(NEED_DISCOVERY_CONFIG, state)


def end_call_node(state: WorkFlow) -> WorkFlow:
    """End call politely"""
    print("\n[Node: End Call]")
    
    ai_response = "I apologize for the confusion. Thank you for your time. Have a great day!"
    print(f"AI: {ai_response}")
    state["message"].append(AIMessage(content=ai_response))
    
    return state


def final_summary_node(state: WorkFlow) -> WorkFlow:
    """Display final summary of collected information"""
    print("\n" + "="*50)
    print("INTERVIEW SUMMARY")
    print("="*50)
    
    print(f"\n--- Introduction ---")
    print(f"Current Role: {state.get('current_role', 'Not provided')}")
    print(f"Experience: {state.get('experience_years', 'Not provided')}")
    print(f"Key Skills: {state.get('key_skills', 'Not provided')}")
    
    print(f"\n--- Need Discovery ---")
    print(f"Industry: {state.get('industry', 'Not provided')}")
    print(f"Company Size: {state.get('company_size', 'Not provided')}")
    print(f"Pain Points: {state.get('pain_points', 'Not provided')}")
    print(f"Current Systems: {state.get('current_systems', 'Not provided')}")
    
    print("\n" + "="*50)
    
    ai_response = "Thank you for your time today. We'll be in touch soon regarding next steps!"
    print(f"\nAI: {ai_response}")
    state["message"].append(AIMessage(content=ai_response))
    
    return state


# ==================== BUILD GRAPH ====================
def build_workflow_graph():
    """Build and compile the LangGraph workflow"""
    
    # Initialize graph
    graph_builder = StateGraph(WorkFlow)
    
    # Add nodes
    graph_builder.add_node("initial_greeting", initial_greeting_node)
    graph_builder.add_node("user_confirmation", user_confirmation_node)
    graph_builder.add_node("introduction", introduction_node)
    graph_builder.add_node("need_discovery", need_discovery_node)
    graph_builder.add_node("end_call", end_call_node)
    graph_builder.add_node("final_summary", final_summary_node)
    
    # Add edges
    graph_builder.add_edge(START, "initial_greeting")
    graph_builder.add_edge("initial_greeting", "user_confirmation")
    
    # Conditional edge after confirmation
    graph_builder.add_conditional_edges(
        "user_confirmation",
        route_after_confirmation,
        {
            "introduction": "introduction",
            "end_call": "end_call"
        }
    )
    
    # Linear flow through conversation nodes
    graph_builder.add_edge("introduction", "need_discovery")
    graph_builder.add_edge("need_discovery", "final_summary")
    
    # End nodes
    graph_builder.add_edge("end_call", END)
    graph_builder.add_edge("final_summary", END)
    
    # Compile
    return graph_builder.compile()


# ==================== MAIN EXECUTION ====================
def main():
    """Main execution function"""
    print("\n" + "="*50)
    print("HR CALLING AGENT - INTERVIEW SYSTEM")
    print("="*50 + "\n")
    
    # Initialize state
    initial_state = {
        "message": [],
        "first_name": "",
        "last_name": "",
        "is_intended_user": "",
        "current_role": "",
        "experience_years": "",
        "key_skills": "",
        "industry": "",
        "company_size": "",
        "pain_points": "",
        "current_systems": ""
    }
    
    # Build and run graph
    graph = build_workflow_graph()
    graph.invoke(initial_state)
    
    print("\n[System] Interview completed!")


if __name__ == "__main__":
    main()
            break
        elif completion_check.startswith("INCOMPLETE"):
            follow_up = completion_check.replace("INCOMPLETE:", "").strip()
            print(f"AI: {follow_up}")
            state["message"].append(AIMessage(content=follow_up))
        else:
            # Unexpected response, move forward
            print("[System] Moving to extraction...")
            break

    # Extract variables
    print(f"\n[Extracting variables for {node_name}...]")

    conversation_history = build_conversation_history(state["message"])
    variable_keys = [var["title"] for var in variables_to_extract]

    extraction_prompt = EXTRACTION_PROMPT.format(
        variables_config=json.dumps(variables_to_extract, indent=2),
        conversation_history=conversation_history,
        variable_keys=json.dumps(variable_keys),
    )

    extraction_messages = [SystemMessage(content=extraction_prompt)]
    extracted_data = llm.invoke(extraction_messages).content

    print(f"[Debug] Raw extraction: {extracted_data}")

    # Parse and store
    extracted_vars = extract_json_from_text(extracted_data)
    for var_config in variables_to_extract:
        var_name = var_config["title"]
        if var_name in extracted_vars:
            state[var_name] = extracted_vars[var_name]
            print(f"[Stored] {var_name}: {extracted_vars[var_name]}")

    return state


def introduction_node(state: WorkFlow) -> WorkFlow:
    """Introduction conversation node"""
    return execute_conversation_node(INTRODUCTION_CONFIG, state)


def need_discovery_node(state: WorkFlow) -> WorkFlow:
    """Need discovery conversation node"""
    return execute_conversation_node(NEED_DISCOVERY_CONFIG, state)


def end_call_node(state: WorkFlow) -> WorkFlow:
    """End call politely"""
    print("\n[Node: End Call]")

    ai_response = (
        "I apologize for the confusion. Thank you for your time. Have a great day!"
    )
    print(f"AI: {ai_response}")
    state["message"].append(AIMessage(content=ai_response))

    return state


def final_summary_node(state: WorkFlow) -> WorkFlow:
    """Display final summary of collected information"""
    print("\n" + "=" * 50)
    print("INTERVIEW SUMMARY")
    print("=" * 50)

    print(f"\n--- Introduction ---")
    print(f"Current Role: {state.get('current_role', 'Not provided')}")
    print(f"Experience: {state.get('experience_years', 'Not provided')}")
    print(f"Key Skills: {state.get('key_skills', 'Not provided')}")

    print(f"\n--- Need Discovery ---")
    print(f"Industry: {state.get('industry', 'Not provided')}")
    print(f"Company Size: {state.get('company_size', 'Not provided')}")
    print(f"Pain Points: {state.get('pain_points', 'Not provided')}")
    print(f"Current Systems: {state.get('current_systems', 'Not provided')}")

    print("\n" + "=" * 50)

    ai_response = (
        "Thank you for your time today. We'll be in touch soon regarding next steps!"
    )
    print(f"\nAI: {ai_response}")
    state["message"].append(AIMessage(content=ai_response))

    return state


# ==================== BUILD GRAPH ====================
def build_workflow_graph():
    """Build and compile the LangGraph workflow"""

    # Initialize graph
    graph_builder = StateGraph(WorkFlow)

    # Add nodes
    graph_builder.add_node("initial_greeting", initial_greeting_node)
    graph_builder.add_node("user_confirmation", user_confirmation_node)
    graph_builder.add_node("introduction", introduction_node)
    graph_builder.add_node("need_discovery", need_discovery_node)
    graph_builder.add_node("end_call", end_call_node)
    graph_builder.add_node("final_summary", final_summary_node)

    # Add edges
    graph_builder.add_edge(START, "initial_greeting")
    graph_builder.add_edge("initial_greeting", "user_confirmation")

    # Conditional edge after confirmation
    graph_builder.add_conditional_edges(
        "user_confirmation",
        route_after_confirmation,
        {"introduction": "introduction", "end_call": "end_call"},
    )

    # Linear flow through conversation nodes
    graph_builder.add_edge("introduction", "need_discovery")
    graph_builder.add_edge("need_discovery", "final_summary")

    # End nodes
    graph_builder.add_edge("end_call", END)
    graph_builder.add_edge("final_summary", END)

    # Compile
    return graph_builder.compile()


# ==================== MAIN EXECUTION ====================
def main():
    """Main execution function"""
    print("\n" + "=" * 50)
    print("HR CALLING AGENT - INTERVIEW SYSTEM")
    print("=" * 50 + "\n")

    # Initialize state
    initial_state = {
        "message": [],
        "first_name": "",
        "last_name": "",
        "is_intended_user": "",
        "current_role": "",
        "experience_years": "",
        "key_skills": "",
        "industry": "",
        "company_size": "",
        "pain_points": "",
        "current_systems": "",
    }

    # Build and run graph
    graph = build_workflow_graph()
    graph.invoke(initial_state)

    print("\n[System] Interview completed!")


if __name__ == "__main__":
    main()
