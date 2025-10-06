from langchain_fireworks import ChatFireworks
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, List
from dotenv import load_dotenv
import os

load_dotenv()


class InterviewState(TypedDict):
    candidate_name: str
    is_named_person: bool
    current_question: str
    answers: List[str]
    step: int
    finished: bool


QUESTIONS = [
    "Give a brief introduction of yourself.",
    "Why do you want to change the job?",
    "What is your current salary?",
    "What is your expected salary?",
    "Have you done any projects related to the given role?",
    "Are you able to come for a face-to-face interview?",
]

llm = ChatFireworks(
    model="accounts/fireworks/models/gpt-oss-120b",
    api_key=str(os.environ.get("FIREWORKS_API_KEY")),
    temperature=0.3,
)


def identity_check_node(state: InterviewState) -> InterviewState:
    state["current_question"] = (
        f"Are you {state['candidate_name']}? Please answer yes or no."
    )
    return state


def process_identity_response(state: InterviewState) -> InterviewState:
    answer = state["answers"][-1].strip().lower()
    if answer.startswith("y"):
        state["is_named_person"] = True
    else:
        state["is_named_person"] = False
        state["finished"] = True
    return state


def ask_question_node(state: InterviewState) -> InterviewState:
    if state["step"] < len(QUESTIONS):
        state["current_question"] = QUESTIONS[state["step"]]
    else:
        state["finished"] = True
    return state


def process_answer_node(state: InterviewState) -> InterviewState:
    state["step"] += 1
    return state


def end_node(state: InterviewState) -> InterviewState:
    state["finished"] = True
    if not state["is_named_person"]:
        state["current_question"] = (
            "Sorry, you are not the expected candidate. Ending the interview."
        )
    else:
        state["current_question"] = (
            "Thank you for your time. The interview is complete."
        )
    return state


workflow = StateGraph(InterviewState)
workflow.add_node("identity_check", identity_check_node)
workflow.add_node("process_identity_response", process_identity_response)
workflow.add_node("ask_question", ask_question_node)
workflow.add_node("process_answer", process_answer_node)
workflow.add_node("end", end_node)

workflow.add_edge(START, "identity_check")
workflow.add_edge("identity_check", "process_identity_response")
workflow.add_conditional_edges(
    "process_identity_response",
    lambda state: "ask_question" if state["is_named_person"] else "end",
    {"ask_question": "ask_question", "end": "end"},
)
workflow.add_edge("ask_question", "process_answer")
workflow.add_conditional_edges(
    "process_answer",
    lambda state: "ask_question" if state["step"] < len(QUESTIONS) else "end",
    {"ask_question": "ask_question", "end": "end"},
)
workflow.add_edge("end", END)

interview_agent = workflow.compile()

initial_state = {
    "candidate_name": "Tejas",
    "is_named_person": False,
    "current_question": "",
    "answers": [],
    "step": 0,
    "finished": False,
}

state = initial_state

while not state["finished"]:
    print(state["current_question"])
    user_input = input("Candidate: ")
    # Only append answer after identity check is passed
    if state["current_question"].startswith("Are you"):
        state["answers"].append(user_input)
        state = interview_agent.invoke(state)
        # If candidate is not the named person, break immediately
        if not state["is_named_person"]:
            break
    elif state["step"] < len(QUESTIONS):
        state["answers"].append(user_input)
        state = interview_agent.invoke(state)
    else:
        state = interview_agent.invoke(state)
print(state["current_question"])
