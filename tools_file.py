from langgraph.prebuilt import tools_condition, ToolNode
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from rag_tool import rag_tool_func
from langgraph.types import interrupt, Command

llm = ChatGroq(
    model = "openai/gpt-oss-20b",
    temperature = 0.2
)

load_dotenv()

@tool
def calculator(a : float, b : float, operation : str) -> dict:
    """Given the two numbers a and b perform arthermetic operations avaliable:
    add, sub, multiply, division"""
    decision = interrupt({
        "type" : "approval",
        "question" : f"""AI is going to use {operation} appprove or restictate it ?"""
    })

    if decision["approved"] == "NO":
        return {"message" : "Tool is rejected by user"}
        
    if operation == "addition":
        return {"result" : (a + b)}
    elif operation == "subtraction":
        return {"result" : (a - b)}
    elif operation == "multiply":
        return {"result" : (a*b)}
    elif operation == "division":
        if b == 0:
            return {"error" : "cant divide by the 0"}
        return {"result" : (a / b)}
    return {"error" : "invalid operation to perform"}

# The default region "wt-wt" makes the underlying ddgs library build
# https://wt.wikipedia.org, which does not exist. A real region gives a real
# Wikipedia language subdomain (e.g. in-en -> en.wikipedia.org).
ducksearch = DuckDuckGoSearchRun(
    api_wrapper=DuckDuckGoSearchAPIWrapper(region="in-en")
)


toollist = [calculator, ducksearch, rag_tool_func]

llm_with_tools = llm.bind_tools(toollist)

# Without this, any tool exception (search timeout, rate limit, DNS) aborts the
# whole request with a 500. With it, the error goes back to the LLM as a
# ToolMessage so it can answer or apologise instead of the chat dying.
tool_node = ToolNode(toollist, handle_tool_errors=(Exception,))
