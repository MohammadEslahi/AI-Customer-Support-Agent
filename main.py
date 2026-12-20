import os, sqlite3
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, api_key=os.getenv("GROQ_API_KEY"))

# DB
conn = sqlite3.connect("support.db", check_same_thread=False)
conn.executescript("""
    CREATE TABLE IF NOT EXISTS orders (order_id TEXT PRIMARY KEY, status TEXT);
    CREATE TABLE IF NOT EXISTS tickets (id INTEGER PRIMARY KEY AUTOINCREMENT, thread_id TEXT, reason TEXT, status TEXT);
    INSERT OR IGNORE INTO orders VALUES ('1001', 'shipped'), ('1002', 'processing');
""")
conn.commit()

# RAG
docs = [
    "Customers can return products within 7 days.",
    "Products must be unused and in original packaging.",
    "Shipping takes 3 to 5 business days.",
    "Refunds take 5 to 10 business days.",
]
emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vdb = Chroma(collection_name="company_kb", embedding_function=emb, persist_directory="./chroma_db")
if not vdb.get()["ids"]:
    vdb.add_texts(docs)

# Tools
@tool
def check_order(order_id: str) -> str:
    """Check order status by ID."""
    row = conn.execute("SELECT status FROM orders WHERE order_id = ?", (order_id,)).fetchone()
    return f"Status: {row[0]}" if row else "Order not found."

@tool
def search_knowledge(query: str) -> str:
    """Search company policies."""
    return "\n".join(d.page_content for d in vdb.similarity_search(query, k=3))

@tool
def create_ticket(reason: str, config: RunnableConfig) -> str:
    """Create a support ticket."""
    tid = config.get("configurable", {}).get("thread_id", "unknown")
    cur = conn.execute("INSERT INTO tickets (thread_id, reason, status) VALUES (?, ?, 'pending')", (tid, reason))
    conn.commit()
    return f"Ticket {cur.lastrowid} created."

tools = [check_order, search_knowledge, create_ticket]
llm_tools = llm.bind_tools(tools)

# Graph
SYS = SystemMessage(content="You are a polite support agent. Use tools for orders/policies, create tickets when needed, reply in user's language.")

def chatbot(state: MessagesState):
    return {"messages": [llm_tools.invoke([SYS] + state["messages"])]}

builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")

mem_conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
graph = builder.compile(checkpointer=SqliteSaver(mem_conn))

# API
app = FastAPI()

class ChatReq(BaseModel):
    message: str
    thread_id: str

@app.post("/chat")
def chat(req: ChatReq):
    res = graph.invoke(
        {"messages": [{"role": "user", "content": req.message}]},
        config={"configurable": {"thread_id": req.thread_id}},
    )
    return {"response": res["messages"][-1].content}