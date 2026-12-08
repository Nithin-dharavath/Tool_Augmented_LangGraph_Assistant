from pydantic import BaseModel
from typing import TypedDict, Annotated, Optional
from langgraph.graph.message import add_messages

class WorkflowState(TypedDict):
    messages: Annotated[list, add_messages]
    summary : str


class ChatRequest(BaseModel):
    human_message: str
    thread_id: Optional[str] = None