# AI Customer Support Agent

A minimal AI customer support agent built with **FastAPI**, **LangGraph**, **Chroma (RAG)**, and **SQLite** with persistent conversation memory (`SqliteSaver`).

## Features
- **Order lookup** via SQLite (`check_order`)
- **Policy Q&A (RAG)** via Chroma + HuggingFace embeddings (`search_knowledge`)
- **Human escalation** via support tickets (`create_ticket`)
- **Persistent memory** per `thread_id` using `SqliteSaver`
- **REST API** powered by FastAPI

## Tech Stack
- FastAPI & Uvicorn
- LangGraph & LangChain (Groq LLM)
- ChromaDB & `sentence-transformers/all-MiniLM-L6-v2`
- SQLite

## Setup & Run

```bash
# 1. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
.venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env             # Windows: copy .env.example .env
# Then add your GROQ_API_KEY inside .env

# 4. Run the server
uvicorn main:app --reload