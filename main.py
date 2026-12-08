from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import tools_condition

from langchain_groq import ChatGroq
from langchain_core.messages.utils import trim_messages, count_tokens_approximately
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.messages import HumanMessage, AIMessage

from schema import WorkflowState, ChatRequest

from dotenv import load_dotenv

import os
import uuid
import sqlite3

from summarise import summarise_stlm

load_dotenv()

app = FastAPI()

from tools_file import tool_node, llm_with_tools

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    streaming=True,
    reasoning_effort = "low",
    max_tokens = 4021
)


def generate_thread_id():
    return str(uuid.uuid4())


# langchain_core's built-in fallback splitter only breaks on newlines, so a
# single-line search/tool result cannot be shortened to fit the token budget.
# Supplying a real splitter lets allow_partial=True actually truncate it.
_TOOL_TEXT_SPLITTER = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=0)


def chatbot_func(state: WorkflowState):
    """Give the answer to human message or use the tools if needed"""
    # Step 1: First, try to summarize if needed (only when messages > 10 and no summary exists)
    # This function returns state update; LangGraph will merge it
    summary_update = summarise_stlm(state)
    
    # Step 2: Merge the summary from the update with existing state
    # If a new summary was generated, use it; otherwise keep existing summary
    new_summary = summary_update.get("summary", state.get("summary", ""))
    
    # Step 3: Get all messages - existing messages + any new summary message
    # LangGraph's add_messages will handle concatenation when we return from the node
    all_messages = state["messages"] + summary_update.get("messages", [])
    
    # Step 4: Trim messages to keep within token limits (keep last N tokens)
    # This trims the full message list (including the summary message if present)
    # max_tokens=200 was smaller than a single search/tool result, and without
    # allow_partial the trimmer drops whole messages -> empty list -> Groq 400.
    trim__messages = trim_messages(
        all_messages,
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=6000,
        allow_partial=True,
        text_splitter=_TOOL_TEXT_SPLITTER.split_text,
    )

    # Step 5: Prepare combined context for LLM
    # If we have a summary, prepend it as context before the trimmed messages
    # This way the LLM has both the summary context AND recent conversation
    # A request with zero messages is invalid, so never let the trim go empty.
    combined_messages = trim__messages or all_messages[-1:]
    if new_summary:
        # Prepend summary as a context message; trim_messages already kept it if within the budget
        combined_messages = [HumanMessage(content=f"Summary of conversation so far: {new_summary}")] + combined_messages
    
    # Step 6: Invoke the LLM with combined context (trimmed messages + summary)
    response = llm_with_tools.invoke(combined_messages)
    return {
        "messages": [response]
    }


def retrive_all_threads():
    all_threads = set()

    for check in checkpointer.list(None):
        each_thread = check.config["configurable"]["thread_id"]
        all_threads.add(each_thread)

    return list(all_threads)


graph = StateGraph(WorkflowState)
graph.add_node("chat_bot", chatbot_func)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_bot")
graph.add_conditional_edges("chat_bot", tools_condition)
graph.add_edge("tools", "chat_bot")

sqlite_connection = sqlite3.connect(database = "chatbot.db", check_same_thread = False)
checkpointer = SqliteSaver(conn = sqlite_connection)

workflow = graph.compile(checkpointer=checkpointer)


@app.post("/chat")
def Chat_Response(request: ChatRequest):
    thread_id = request.thread_id or generate_thread_id()
    config = {"configurable": {"thread_id": thread_id}}

    def generate_chunk():
        for chunk, metadata in workflow.stream(
            {"messages": [HumanMessage(content=request.human_message)]},
            config=config,
            stream_mode="messages",
        ):
            node = metadata.get("langgraph_node") if isinstance(metadata, dict) else None
            if node == "chat_bot" and getattr(chunk, "content", None):
                yield chunk.content

    return StreamingResponse(generate_chunk(), media_type="text/plain")


@app.get("/history/{thread_id}")
def thread_history(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    state = workflow.get_state(config)
    values = (state.values or {}) if state else {}
    messages = values.get("messages", []) or []
    out = []
    for msg in messages:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        out.append({"role": role, "content": getattr(msg, "content", "")})
    return {"messages": out}