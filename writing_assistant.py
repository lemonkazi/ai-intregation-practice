"""
ai_writing_assistant_langgraph.py

AI Writing Assistant with LangChain + LangGraph

pip install langchain langgraph langsmith langchain-groq langchain_community streamlit
export GROQ_API_KEY=your_key_here

Run:
  streamlit run ai_writing_assistant_langgraph.py
"""

import os
import json
import streamlit as st
from typing import Annotated, Literal
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

# --------------------------
# LLM Setup
# --------------------------
groq_api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model="openai/gpt-oss-120b", groq_api_key=groq_api_key)

# --------------------------
# State
# --------------------------
class State(TypedDict):
    messages: Annotated[list, "add_message"]
    answer: str

# --------------------------
# Tools
# --------------------------
@tool
def grammar_corrector(text: str) -> str:
    """Correct grammar, punctuation, and clarity issues in the text."""
    prompt = f"Correct the grammar, punctuation, and clarity of the following text. Return only the corrected text:\n\n{text}"
    resp = llm.invoke(prompt)
    return resp.content.strip()

@tool
def sentence_rewriter(text: str, goal: str = "improve clarity and flow") -> str:
    """Rewrite sentences for clarity, concision, or flow based on goal."""
    prompt = f"Rewrite the following text to {goal}. Return only the rewritten text:\n\n{text}"
    resp = llm.invoke(prompt)
    return resp.content.strip()

@tool
def tone_adjuster(text: str, tone: str = "neutral") -> str:
    """Adjust the tone of text (e.g., formal, casual, professional)."""
    prompt = f"Adjust the tone of the following text to {tone}. Return only the adjusted text:\n\n{text}"
    resp = llm.invoke(prompt)
    return resp.content.strip()

@tool
def content_generator(topic: str, style: str = "neutral") -> str:
    """Generate a short paragraph on a topic in the given style."""
    prompt = f"Generate a short paragraph about '{topic}' in a {style} style. Return only the generated text."
    resp = llm.invoke(prompt)
    return resp.content.strip()

@tool
def synonyms_suggester(text: str, n: int = 5) -> str:
    """Suggest synonyms for important words. Returns JSON format."""
    prompt = f"Suggest up to {n} synonyms for important words in this text. Return in JSON format:\n\n{text}"
    resp = llm.invoke(prompt)
    return resp.content.strip()

# --------------------------
# Agents
# --------------------------
def router_agent(state: State) -> State:
    """Capture user query and put into state if not already present."""
    if not state.get("messages"):
        user_query = input("Enter your query: ")
        state["messages"] = [HumanMessage(content=user_query)]
    return state

def editor_agent(state: State) -> State:
    """Agent for editing/improving text."""
    agent = create_react_agent(llm, [grammar_corrector, sentence_rewriter, tone_adjuster, synonyms_suggester])
    result = agent.invoke({"messages": state["messages"]})
    state["answer"] = result["messages"][-1].content
    return state

def generator_agent(state: State) -> State:
    """Agent for generating new content."""
    agent = create_react_agent(llm, [content_generator, tone_adjuster])
    result = agent.invoke({"messages": state["messages"]})
    state["answer"] = result["messages"][-1].content
    return state

# --------------------------
# Routing logic
# --------------------------
def routing_logic(state: State) -> Literal["editor_agent", "generator_agent"]:
    user_query = state["messages"][0].content
    prompt = f"""
    You are a router agent. Decide the correct agent:
    Query: {user_query}

    Options:
    - editor_agent: if the user asks to edit, improve, correct, rephrase, or polish text
    - generator_agent: if the user asks to create, draft, generate, or write new text
    Respond with only one: editor_agent or generator_agent.
    """
    resp = llm.invoke(prompt)
    decision = resp.content.strip().lower()
    if "editor_agent" in decision:
        return "editor_agent"
    elif "generator_agent" in decision:
        return "generator_agent"
    else:
        return "editor_agent" if "edit" in user_query or "improve" in user_query else "generator_agent"

# --------------------------
# Build LangGraph workflow
# --------------------------
workflow = StateGraph(State)
workflow.add_node("router_agent", router_agent)
workflow.add_node("editor_agent", editor_agent)
workflow.add_node("generator_agent", generator_agent)

workflow.add_edge(START, "router_agent")
workflow.add_conditional_edges(
    "router_agent",
    routing_logic,
    {
        "editor_agent": "editor_agent",
        "generator_agent": "generator_agent"
    }
)
workflow.add_edge("editor_agent", END)
workflow.add_edge("generator_agent", END)
agents = workflow.compile()

# --------------------------
# Streamlit UI
# --------------------------
st.title("AI Writing Assistant (LangGraph)")
st.caption("Powered by Groq Llama3 + LangGraph")

user_input = st.text_area("Enter your text or topic:")
if st.button("Submit"):
    if not user_input.strip():
        st.warning("Please provide input text.")
    else:
        result = agents.invoke({"messages": [HumanMessage(content=user_input)], "answer": ""})
        st.markdown("### AI Response")
        st.write(result["answer"])
