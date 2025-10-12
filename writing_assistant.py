"""
ai_writing_assistant_streamlit.py

AI Writing Assistant with LangChain + LangGraph + Streamlit

pip install langchain langgraph langsmith langchain-groq langchain_community streamlit
export GROQ_API_KEY=your_key_here

Run:
  streamlit run ai_writing_assistant_streamlit.py
"""

import os
import streamlit as st
from typing import Annotated
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage

# --------------------------
# Page Configuration
# --------------------------
st.set_page_config(
    page_title="AI Writing Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------
# Custom CSS
# --------------------------
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 2rem;
    }
    .tool-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #2E86AB;
        margin: 1rem 0;
    }
    .result-container {
        background-color: #e8f5e8;
        padding: 1.5rem;
        border-radius: 10px;
        border: 1px solid #28a745;
        margin: 1rem 0;
    }
    .stTextArea textarea {
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------
# Environment Setup
# --------------------------
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    st.error("❌ GROQ_API_KEY environment variable not found! Please set it before running the app.")
    st.info("Run: export GROQ_API_KEY=your_key_here")
    st.stop()

# --------------------------
# Initialize Session State
# --------------------------
if 'agent' not in st.session_state:
    st.session_state.agent = None
if 'history' not in st.session_state:
    st.session_state.history = []

# --------------------------
# LLM Setup
# --------------------------
llm = ChatGroq(model="openai/gpt-oss-120b", groq_api_key=groq_api_key, temperature=0.3)

# --------------------------
# Tools Definition
# --------------------------
@tool
def text_analyzer(text: str) -> str:
    """Analyze text for readability, tone, grammar issues, and provide improvement suggestions."""
    prompt = f"""
    Analyze the following text comprehensively:

    Text: {text}

    Provide analysis for:
    1. Readability level (simple/moderate/complex)
    2. Current tone (formal/informal/neutral/positive/negative)
    3. Grammar and spelling issues found
    4. Structure and flow assessment
    5. Specific suggestions for improvement

    Format your response clearly with sections for each analysis point.
    """
    resp = llm.invoke(prompt)
    return resp.content.strip()

@tool
def grammar_corrector(text: str) -> str:
    """Fix grammar, spelling, punctuation, and basic syntax errors in text."""
    prompt = f"""
    Carefully correct all grammar, spelling, punctuation, and syntax errors in the following text.
    Preserve the original meaning, style, and voice as much as possible.
    Only fix clear errors - don't change stylistic choices unless they're incorrect.

    Text to correct: {text}

    Return only the corrected text without any explanations.
    """
    resp = llm.invoke(prompt)
    return resp.content.strip()

@tool
def style_enhancer(text: str, target_style: str = "clear and engaging") -> str:
    """Enhance the writing style to make it more engaging and readable."""
    prompt = f"""
    Enhance the following text to make it more {target_style}.

    Improvements to focus on:
    - Better sentence variety and rhythm
    - Smoother transitions between ideas
    - More precise and engaging word choices
    - Improved overall flow and readability
    - Maintain the original message and meaning

    Original text: {text}

    Return only the enhanced text.
    """
    resp = llm.invoke(prompt)
    return resp.content.strip()

@tool
def tone_adjuster(text: str, target_tone: str) -> str:
    """Adjust the tone of text to match a specific style or audience."""
    prompt = f"""
    Adjust the tone of the following text to be more {target_tone}.

    Consider these aspects:
    - Vocabulary level and word choice
    - Sentence structure and length
    - Level of formality
    - Emotional appeal and engagement
    - Audience appropriateness

    Original text: {text}

    Return only the tone-adjusted text.
    """
    resp = llm.invoke(prompt)
    return resp.content.strip()

@tool
def content_expander(text: str, expansion_focus: str = "details and examples") -> str:
    """Expand text by adding more details, examples, or explanations."""
    prompt = f"""
    Expand the following text by adding {expansion_focus}.

    Enhancement guidelines:
    - Add relevant details that support the main points
    - Include concrete examples where appropriate
    - Provide clearer explanations of concepts
    - Maintain logical flow and coherence
    - Don't add unnecessary filler content

    Original text: {text}

    Return the expanded version.
    """
    resp = llm.invoke(prompt)
    return resp.content.strip()

@tool
def text_summarizer(text: str, summary_style: str = "concise") -> str:
    """Create a summary of the text in the specified style."""
    prompt = f"""
    Create a {summary_style} summary of the following text.

    Summary requirements:
    - Capture all key points and main ideas
    - Maintain logical structure
    - Use appropriate length for {summary_style} style
    - Preserve important details while removing redundancy

    Text to summarize: {text}

    Return only the summary.
    """
    resp = llm.invoke(prompt)
    return resp.content.strip()

# --------------------------
# Tools List
# --------------------------
tools = [
    text_analyzer,
    grammar_corrector,
    style_enhancer,
    tone_adjuster,
    content_expander,
    text_summarizer
]

# Bind tools to the LLM
llm_with_tools = llm.bind_tools(tools)

# --------------------------
# State Definition
# --------------------------
class State(TypedDict):
    messages: Annotated[list[BaseMessage], "The conversation messages"]

# --------------------------
# Graph Nodes
# --------------------------
def tool_calling_llm(state: State) -> State:
    """Main LLM node that decides which tools to call based on user input."""
    messages = state["messages"]

    system_message = SystemMessage(content="""
    You are an intelligent writing assistant with access to specialized tools.
    Analyze the user's request and call the appropriate tools to help them.

    Available tools:
    - text_analyzer: Analyze text quality, readability, tone, and issues
    - grammar_corrector: Fix grammar, spelling, and punctuation errors
    - style_enhancer: Improve writing style and flow
    - tone_adjuster: Change tone (formal, casual, professional, etc.)
    - content_expander: Add more details and examples
    - text_summarizer: Create summaries in different styles

    IMPORTANT: You MUST call at least one tool to help the user. Don't just respond with text.
    Choose the most appropriate tool(s) based on what the user is asking for.
    """)

    full_messages = [system_message] + messages
    response = llm_with_tools.invoke(full_messages)
    return {"messages": messages + [response]}

# --------------------------
# Graph Creation
# --------------------------
def create_graph():
    """Create the LangGraph workflow"""
    graph_builder = StateGraph(State)

    # Add nodes
    graph_builder.add_node("tool_calling_llm", tool_calling_llm)
    graph_builder.add_node("tools", ToolNode(tools))

    # Add edges
    graph_builder.add_edge(START, "tool_calling_llm")
    graph_builder.add_conditional_edges("tool_calling_llm", tools_condition)
    graph_builder.add_edge("tools", END)

    return graph_builder.compile()

# Initialize the agent
if st.session_state.agent is None:
    with st.spinner("🤖 Initializing AI Assistant..."):
        st.session_state.agent = create_graph()

# --------------------------
# Sidebar
# --------------------------
with st.sidebar:
    st.markdown("### 🛠️ Available Tools")
    tools_info = {
        "📊 Text Analyzer": "Analyze readability, tone, and grammar issues",
        "✏️ Grammar Corrector": "Fix grammar, spelling, and punctuation",
        "🎨 Style Enhancer": "Improve writing style and flow",
        "🎭 Tone Adjuster": "Adjust tone and formality level",
        "📝 Content Expander": "Add details and examples",
        "📄 Text Summarizer": "Create concise summaries"
    }

    for tool, description in tools_info.items():
        st.markdown(f"**{tool}**  \n{description}")

    # st.markdown("---")
    # st.markdown("### ℹ️ Setup")
    # st.markdown("✅ API key configured from environment")
    # st.markdown("Make sure to set your API key:")
    # st.code("export GROQ_API_KEY=your_key_here", language="bash")

    if st.session_state.history:
        st.markdown("---")
        st.markdown("### 📚 Recent History")
        st.markdown(f"Total requests: {len(st.session_state.history)}")

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()

# --------------------------
# Main Interface
# --------------------------
st.markdown('<h1 class="main-header">🤖 AI Writing Assistant</h1>', unsafe_allow_html=True)
st.markdown("*Powered by LangGraph + Groq*")

# Quick action buttons
st.markdown("### 🚀 Quick Actions")
col1, col2, col3, col4 = st.columns(4)

with col1:
    analyze_btn = st.button("📊 Analyze Text", use_container_width=True)
with col2:
    grammar_btn = st.button("✏️ Fix Grammar", use_container_width=True)
with col3:
    enhance_btn = st.button("🎨 Enhance Style", use_container_width=True)
with col4:
    summarize_btn = st.button("📄 Summarize", use_container_width=True)

# Text input area
st.markdown("### 📝 Enter your text:")
user_text = st.text_area(
    "",
    height=200,
    placeholder="Paste your text here or describe what you'd like me to help you with...",
    key="text_input"
)

# Advanced options
with st.expander("🔧 Advanced Options"):
    col1, col2 = st.columns(2)

    with col1:
        tone_option = st.selectbox(
            "Target Tone:",
            ["formal", "casual", "professional", "friendly", "persuasive", "academic", "conversational"],
            help="Choose the tone for tone adjustment"
        )

    with col2:
        style_option = st.selectbox(
            "Style Enhancement:",
            ["clear and engaging", "professional", "creative", "technical", "simple", "sophisticated"],
            help="Choose the style for enhancement"
        )

    summary_style = st.selectbox(
        "Summary Style:",
        ["concise", "bullet-points", "executive", "key-points", "detailed"],
        help="Choose the summary format"
    )

    expansion_focus = st.selectbox(
        "Expansion Focus:",
        ["details and examples", "explanations", "context", "background", "technical details"],
        help="Choose what to focus on when expanding"
    )

# Custom request input
st.markdown("### 💬 Or make a custom request:")
custom_request = st.text_input(
    "",
    placeholder="e.g., 'Make this more professional', 'Adjust tone to be casual', 'Expand with examples'",
    key="custom_input"
)

# Process button
process_btn = st.button("🔄 Process Request", type="primary", use_container_width=True)

# Handle button clicks and processing
request_text = ""

if analyze_btn and user_text:
    request_text = f"Analyze this text: {user_text}"
elif grammar_btn and user_text:
    request_text = f"Fix the grammar in: {user_text}"
elif enhance_btn and user_text:
    request_text = f"Enhance the style of this text to be {style_option}: {user_text}"
elif summarize_btn and user_text:
    request_text = f"Create a {summary_style} summary of this text: {user_text}"
elif process_btn and custom_request and user_text:
    request_text = f"{custom_request}: {user_text}"
elif process_btn and custom_request:
    request_text = custom_request

# Process the request
if request_text:
    if st.session_state.agent is None:
        st.error("❌ Agent not initialized. Please refresh the page.")
    else:
        with st.spinner("🤖 Processing your request..."):
            try:
                # Run the agent
                result = st.session_state.agent.invoke({
                    "messages": [HumanMessage(content=request_text)]
                })

                # Store in history
                st.session_state.history.append({
                    "request": request_text,
                    "result": result,
                    "timestamp": __import__('datetime').datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })

                # Display results
                st.markdown("---")
                st.markdown("### ✨ Results")

                messages = result["messages"]

                # Show tools used
                tools_used = []
                for msg in messages:
                    if hasattr(msg, 'tool_calls') and msg.tool_calls:
                        tools_used = [tc['name'] for tc in msg.tool_calls]
                        break

                if tools_used:
                    st.success(f"🛠️ Tools used: {', '.join(tools_used)}")

                # Show results
                result_found = False
                for msg in messages:
                    if hasattr(msg, 'tool_call_id') and hasattr(msg, 'content'):
                        result_found = True
                        st.markdown('<div class="result-container">', unsafe_allow_html=True)
                        st.markdown("**📄 Result:**")
                        st.write(msg.content)
                        st.markdown('</div>', unsafe_allow_html=True)

                        # Add copy button
                        if st.button("📋 Copy Result", key=f"copy_{len(st.session_state.history)}"):
                            st.code(msg.content)
                            st.success("Result copied to display above!")

                if not result_found:
                    st.warning("No tool results found. The assistant may not have called any tools.")

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.error("Please check your API key and try again.")
                st.exception(e)  # Show full traceback for debugging

# Display History
if st.session_state.history:
    st.markdown("---")
    st.markdown("### 📚 Recent History")

    # Show last few requests
    for i, item in enumerate(reversed(st.session_state.history[-3:])):
        idx = len(st.session_state.history) - i
        with st.expander(f"Request {idx}: {item['request'][:60]}..."):
            st.markdown(f"**⏰ Time:** {item['timestamp']}")
            st.markdown(f"**📝 Request:** {item['request']}")

            # Show results from history
            messages = item['result']['messages']
            for msg in messages:
                if hasattr(msg, 'tool_call_id') and hasattr(msg, 'content'):
                    st.markdown("**📄 Result:**")
                    st.write(msg.content)
                    break

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 14px;">
    Made with ❤️ using Streamlit, LangGraph & Groq API<br>
    <em>Intelligent Writing Assistant powered by AI</em>
</div>
""", unsafe_allow_html=True)
