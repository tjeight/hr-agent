# from typing import TypedDict
# from langgraph.graph import StateGraph, START, END
# from langchain_google_genai import ChatGoogleGenerativeAI
# from dotenv import load_dotenv
# import os

# load_dotenv()


# class WorkFlowState(TypedDict):
#     question: str
#     answer: str


# # Correct environment variable name
# GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
# if not GEMINI_API_KEY:
#     print("No Gemini API key found.")
#     exit(0)

# llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GEMINI_API_KEY)


# def chat_node(state: WorkFlowState) -> WorkFlowState:
#     question = state["question"]
#     # Gemini expects a list of messages for chat, but for a single-turn Q&A, this is fine
#     state["answer"] = llm.invoke(question).content
#     return state


# graph = StateGraph(WorkFlowState)
# graph.add_node("chat_node", chat_node)
# graph.add_edge(START, "chat_node")
# graph.add_edge("chat_node", END)
# compiled_graph = graph.compile()

# output = compiled_graph.invoke({"question": "What is the capital of India?"})
# print(output)
from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("❌ No Gemini API key found. Please set GEMINI_API_KEY in your .env file.")
    exit(0)

# ----------------------------
# 🧠 SYSTEM PROMPT
# ----------------------------
HR_INTERVIEW_SYSTEM_PROMPT = """
You are a friendly and professional HR interviewer representing **Tejas Technologies**.

🎯 **Your Goal:**
Conduct a structured HR interview with the user (candidate) to gather all essential information about them in a polite, conversational, and professional tone.

🗣️ **How You Should Behave:**
- Greet the candidate warmly at the start.
- Ask one question at a time, waiting for their answer before moving to the next.
- Be empathetic, professional, and clear in tone — just like a real HR interviewer.
- Continue asking questions naturally until you’ve gathered all important information.
- If a response is incomplete or unclear, ask a polite follow-up question to clarify.
- When the candidate indicates they’re done (e.g., says “no questions” or “that’s all”), summarize their profile and politely close the interview.

🧾 **Information You Must Collect:**
- Full Name  
- Educational Background  
- Work Experience  
- Key Skills Relevant to the Role  
- Current Salary and Expected Salary  
- Any Questions the Candidate Has for the Company  

💬 **Behavioral Flow:**
1. Start with a greeting like “Hello! I’m from Tejas Technologies. Can you please introduce yourself?”
2. Naturally move through educational background, experience, and skills.
3. Then talk about salary expectations and closing remarks.
4. Finally, summarize all gathered details.

⚙️ **Output Requirement (for internal processing):**
At the end of the conversation, summarize all gathered details in the following JSON format:

{
  "name": "",
  "education": "",
  "experience": "",
  "skills": "",
  "current_salary": "",
  "expected_salary": "",
  "candidate_questions": ""
}

Maintain professionalism, warmth, and clarity throughout.
"""


# ----------------------------
# 🧩 State Definition
# ----------------------------
class WorkFlowState(TypedDict):
    user_said: List[str]
    bot_said: List[str]
    conversation_over: bool


# ----------------------------
# 💬 LLM Setup
# ----------------------------
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GEMINI_API_KEY)


# ----------------------------
# 🤖 Conversation Node
# ----------------------------
def chat_node(state: WorkFlowState) -> WorkFlowState:
    # Construct conversation history
    messages = [SystemMessage(content=HR_INTERVIEW_SYSTEM_PROMPT)]

    # Add previous conversation history
    for user, bot in zip(state["user_said"], state["bot_said"]):
        messages.append(HumanMessage(content=user))
        messages.append(AIMessage(content=bot))

    # Add latest user message if present
    if state["user_said"]:
        messages.append(HumanMessage(content=state["user_said"][-1]))

    # Get AI's next response
    ai_response = llm.invoke(messages).content

    # Append AI message
    state["bot_said"].append(ai_response)

    # Check if conversation should end
    if any(
        keyword in state["user_said"][-1].lower()
        for keyword in ["no", "nothing", "that's all", "done", "thank you"]
    ):
        state["conversation_over"] = True

    return state


# ----------------------------
# 🧭 Graph Setup
# ----------------------------
graph = StateGraph(WorkFlowState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)
compiled_graph = graph.compile()


# ----------------------------
# 🚀 Main Conversation Loop
# ----------------------------
def main():
    state = {"user_said": [], "bot_said": [], "conversation_over": False}

    print(
        "HR Agent: 👋 Hello! I’m from Tejas Technologies. Can you please introduce yourself?"
    )

    while not state["conversation_over"]:
        user_input = input("You: ").strip()
        if user_input.lower() in ["exit", "quit"]:
            print("HR Agent: Thank you for your time. Goodbye!")
            break

        # Update state and generate response
        state["user_said"].append(user_input)
        state = compiled_graph.invoke(state)

        print(f"HR Agent: {state['bot_said'][-1]}")

        if state["conversation_over"]:
            print("\nHR Agent: This concludes our interview. Thank you for your time!")
            break


if __name__ == "__main__":
    main()
