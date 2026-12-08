# LangGraph Chat Bot

A small learning project: a chatbot built with **LangGraph** + **LangChain** + **Groq**, exposed through a **FastAPI** backend and a **Streamlit** frontend. Conversations are persisted per thread in SQLite, the bot can call tools (calculator, web search, RAG over a PDF), summarize long conversations, and includes a `LangGraph` human-in-the-loop `interrupt` in the calculator tool (the resume path is not wired end-to-end yet).

## Features

- **LangGraph state machine** — `chat_bot` node + `tools` node, routed with `tools_condition`.
- **Persistent threads** — `SqliteSaver` checkpointer stores state in `chatbot.db`, so conversations can be resumed by `thread_id`.
- **Tool calling** — calculator, DuckDuckGo search, and a RAG tool over `Resources/MCP_Server.pdf`.
- **Human-in-the-loop (partial)** — the calculator calls `interrupt(...)` before doing arithmetic, so the graph pauses for approval. The API and Streamlit UI do not yet resume the graph with a `Command`.
- **Streaming responses** — FastAPI streams tokens via `StreamingResponse` (`stream_mode="messages"`).
- **Conversation summarization** — once a thread has no summary and more than 10 messages, an LLM summary is generated and re-injected as context on later turns. Old messages are not removed.
- **Message trimming** — `trim_messages` keeps the prompt within a token budget (`max_tokens=200`).
- **RAG** — PDF → chunks → HuggingFace embeddings → Qdrant (local, `qdrant_db/`). The index is rebuilt on every tool call. See `improvements.md` for ideas.
- **Streamlit UI** — chat interface, thread list, backend URL setting, and sidebar approval controls (UI-only; they do not gate the request yet).

## Tech stack

- Python 3.11 (the checked-in `venv/` was created with 3.11.9)
- LangGraph 1.2.19, `langgraph-checkpoint-sqlite` 3.1.3
- LangChain 1.4.8, `langchain-core` 1.7.4, `langchain-groq` 1.1.3
- Groq model: `openai/gpt-oss-20b`
- FastAPI 0.162 + Uvicorn 0.54
- Streamlit 1.66
- SQLite (checkpointing), Qdrant (vector store)
- HuggingFace `sentence-transformers/all-MiniLM-L6-v2` embeddings (`sentence-transformers` 6.3)
- DuckDuckGo search (`duckduckgo_search` 8.1 / `ddgs` 9.16)

Full pinned versions are in `requirements.txt`.

## Project structure

```
chat_bot_langgraph/
├── main.py                  # FastAPI app + LangGraph graph + checkpointing + endpoints
├── schema.py                # WorkflowState TypedDict + ChatRequest Pydantic model
├── streamlit_frontend.py    # Streamlit chat UI
├── tools_file.py            # Tool definitions (calculator, ducksearch, rag) + bound LLM
├── summarise.py             # Conversation summarization logic
├── rag_tool.py              # RAG tool: PDF loading, chunking, Qdrant retrieval
├── Longterm.py              # Standalone exploration of LangGraph InMemoryStore (long-term memory)
├── requirements.txt         # Pinned dependencies
├── chatbot.db               # SQLite checkpoints (committed)
├── qdrant_db/               # Local Qdrant vector store (committed)
├── Resources/               # Source PDF for RAG (ignored)
├── .env                     # API keys (not committed)
├── .gitignore
└── improvements.md          # Personal learning notes (ignored)
```

## Prerequisites

- Python 3.11
- A Groq API key
- (Optional) LangSmith API key for tracing
- (Optional) HuggingFace token for embeddings download

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
# Create a .env file with:
# GROQ_API_KEY=...
# LANGCHAIN_TRACING_V2=true            (optional)
# LANGCHAIN_ENDPOINT=...               (optional)
# LANGCHAIN_API_KEY=...                (optional)
# LANGCHAIN_PROJECT=chatbot_langgraph   (optional)
# HUGGINGFACE_API_KEY=...              (optional)
```

> Note: the checked-in `requirements.txt` is UTF-16 encoded. If `pip` reports invalid requirements, re-save it as UTF-8 first.

## Running

Start the backend first, then the frontend from the repository root (the frontend imports `main` to list threads).

```bash
# Terminal 1 - backend (port 8080)
uvicorn main:app --reload --port 8080

# Terminal 2 - frontend
streamlit run streamlit_frontend.py
```

Open the Streamlit URL (usually `http://localhost:8501`). Set the backend URL in the sidebar if needed (default `http://localhost:8080`).

## API

### `POST /chat`

Request body:

```json
{
  "human_message": "What is MCP?",
  "thread_id": "optional-uuid"
}
```

- If `thread_id` is omitted, a new UUID thread is created.
- Response is a streamed plain-text reply.
- The response does **not** return the generated `thread_id`; the client must keep track of it.

### `GET /history/{thread_id}`

Returns the stored messages for a thread:

```json
{
  "messages": [
    { "role": "user", "content": "..." },
    { "role": "assistant", "content": "..." }
  ]
}
```

## How it works (concepts)

- **State**: `WorkflowState` in `schema.py` is a `TypedDict` with `messages` (reduced by `add_messages`) and `summary`. `ChatRequest` is the Pydantic request model.
- **Graph**: `START -> chat_bot -> (tools_condition) -> tools -> chat_bot -> END`.
- **Checkpointing**: `SqliteSaver` persists state per `thread_id`, enabling resume and thread listing via `retrive_all_threads()`.
- **Tools**: defined with `@tool`, collected into `toollist`, bound to the LLM with `bind_tools`, executed by `ToolNode`.
- **HITL**: the calculator calls `interrupt(...)`; the graph pauses, but no `Command(resume=...)` is sent by the backend or frontend yet.
- **Streaming**: `workflow.stream(..., stream_mode="messages")` yields `(chunk, metadata)`; only chunks from the `chat_bot` node with content are yielded.
- **Summarization**: `summarise_stlm` runs inside `chatbot_func`; when there is no summary and messages exceed 10, it generates one and appends a summary message. The summary is prepended again on later turns.
- **Trimming**: `trim_messages(strategy="last", max_tokens=200)` keeps recent context within budget.
- **RAG**: `PyPDFLoader` → `RecursiveCharacterTextSplitter` (chunk 600 / overlap 150) → `HuggingFaceEmbeddings` → `QdrantVectorStore` (local) → similarity retriever (k=3), rebuilt per call.

## Known limitations

- **HITL is not end-to-end**: the calculator pauses, but nothing resumes it with a `Command`.
- **Frontend approval is a no-op**: the sidebar Yes/No buttons do not gate tool use.
- **Thread listing is in-process**: the frontend imports `retrive_all_threads` from `main` instead of using an HTTP endpoint, so it must run from the repo root with the backend dependencies installed.
- **RAG is rebuilt per call**: the PDF is re-loaded, re-chunked, re-embedded, and re-indexed on every tool call.

## Notes

- `Longterm.py` is a standalone script exploring LangGraph's `InMemoryStore` (long-term memory). It is not wired into the main graph.
- `Resources/`, `venv/`, `.env`, `.claude/`, and `improvements.md` are git-ignored.
- `chatbot.db` and `qdrant_db/` are committed local state directories; delete them to start fresh.

## Learning improvements

See `improvements.md` for a list of small, concept-deepening tweaks you can try. It is intentionally not committed.
