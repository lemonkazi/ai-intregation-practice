#pip install langchain langgraph langsmith langchain-groq langchain_community langchain-tavily

from typing import Annotated, Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langchain_core.messages import HumanMessage
import os


# api keys
groq_api_key = os.getenv("GROQ_API_KEY")
tavily_api_key = os.getenv("TAVILY_API_KEY")


# llm set
llm = ChatGroq(model="llama3-70b-8192",groq_api_key=groq_api_key)


# Initialize Tavily Search Tool
search = TavilySearch(max_results=3,tavily_api_key=tavily_api_key)

# Define State
class State(TypedDict):
    messages: Annotated[list, "add_message"]
    answer: str


# Define Tool
@tool
def web_search(query: str) -> str:
    """
    Perform a real-time web search using tavily API.
    Args:
        query(str): The search query string.
    Returns:
        str: Formatted search result or error message.
    """
    try:
       # Assuming result is a list of dictionaries with 'title' and 'content' keys
        result = search.invoke(query)  # missing line
        if isinstance(result, list) and result:
            formatted_result = "\n".join(
                f"Title: {item.get('title', 'No title')}\n"
                f"Content: {item.get('content', 'No content')}\n"
                f"Status: 200\n"
                f"---\n"
                for item in result
            )
        else:
            formatted_result = "Status: 200\nNo results found."
        return formatted_result
    except Exception as e:
        return f"Error: {str(e)}"
@tool
def math_solver(expression: str) -> str:
    """Solve a mathmatical expression or problem.
    Args:
        expression(str): a mathmatical expression or problem.
    Returns:
        str: The computted result or error message.
    """
    try:
        # a simple expression evaluation for basic arithmatic
        if all(c in "0123456789.+-*/() " for c in expression):
              result = eval(expression,{"__builtins__": {}},{})
              return str(result)
        else:
              #for complex math problem use LLM
              prompt = f"Solve the following math problem and return only the final answer: {expression}"
              response = llm.invoke(prompt)
              return response.content.strip()

    except Exception as e:
        return f"Error: {str(e)}"


#define route
def router_agent(state: State) -> State:
    """
    Capture user query and update the state
    """
    print("-----Router agent------")
    if not state.get("messages"):
        user_query = input("Input user query: ")
        state["messages"] = [user_query]
    return state

def search_agent(state: State) -> State:
    """
    Process queries using web search and using React Style agent.
    """
    print("-----Search agent------")
    agent = create_react_agent(llm, [web_search])
    result = agent.invoke({"messages": state["messages"]})
    state["answer"] = result["messages"][-1].content
    return state

def math_agent(state: State) -> State:
    """
    Solve math problem using math_solver tool
    """
    print("-----Math agent------")
    agent = create_react_agent(llm, [math_solver])
    result = agent.invoke({"messages": state["messages"]})
    state["answer"] = result["messages"][-1].content
    return state

#define docs link
agent_docs = {
    "search_agent": search_agent.__doc__,
    "math_agent": math_agent.__doc__
}

def routing_logic(state: State) -> Literal["math_agent", "search_agent"]:
    """
    Use the LLM to decide whether the query is for math or search.
    """
    user_query = state["messages"][0].content  # ✅ get raw string

    prompt = f"""
    You are a router agent. Choose the best agent for this query:

    Query: {user_query}

    Available Agents:
    - math_agent: {agent_docs['math_agent']}
    - search_agent: {agent_docs['search_agent']}

    Respond with only the agent name (math_agent or search_agent).
    """

    response = llm.invoke(prompt)
    decision = response.content.strip().lower()
    print(f"Routing to: {decision}")

    # ✅ Return the decision directly if it's valid
    if "math_agent" in decision:
        return "math_agent"
    elif "search_agent" in decision:
        return "search_agent"
    else:
        # fallback heuristic
        return "math_agent" if any(c in user_query for c in "+-*/=") else "search_agent"


# Build the Graph
workflow = StateGraph(State)

# Add nodes
workflow.add_node("router_agent", router_agent)
workflow.add_node("search_agent", search_agent)
workflow.add_node("math_agent", math_agent)

# Add edges
workflow.add_edge(START, "router_agent")
workflow.add_conditional_edges(
    "router_agent",
    routing_logic,
    {
        "math_agent": "math_agent",
        "search_agent": "search_agent"
    }
)
workflow.add_edge("search_agent", END)
workflow.add_edge("math_agent", END)

# Compile the graph
agents = workflow.compile()


import streamlit as st

# Create Streamlit web interface
st.title("AI Math Tutor & Web Assistant")
st.markdown("## Powered by Groq/Llama3 and LangGraph")
st.caption("This agent can solve math problems and perform web searches")

# Run the agent
user_input = st.text_input("Enter your query (or 'exit' to quit):", key="user_input")

if user_input:
    if user_input.lower() in ["exit", "quit"]:
        st.success("Exiting the AI math Tutor. Goodbye!")
    else:
        try:
            result = agents.invoke({
                "messages": [HumanMessage(content=user_input)],
                "answer": ""
            })
            st.markdown("### AI Response:")
            st.write(result['answer'])
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
