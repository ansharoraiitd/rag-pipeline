# RAG Pipeline

A complete Retrieval Augmented Generation system — load documents,
ask questions, get accurate grounded answers with conversation memory.

## What this demonstrates
- Semantic search using vector embeddings (without keyword matching)
- Document chunking with overlap to preserve context at boundaries
- ChromaDB vector database — store and search embeddings
- Grounded generation — model answers ONLY from retrieved context
- Conversation memory inside a RAG pipeline

---

## How it works

```
Documents
    ↓
Split into chunks (300 chars, 50 char overlap)
    ↓
Each chunk → Gemini Embedding Model → vector [0.23, -0.87, ...]
    ↓
Vectors stored in ChromaDB

At query time:
User question → embed → search ChromaDB → retrieve top 3 chunks
    ↓
Chunks + question + history → LLM → grounded answer
```

**Grounding** — the system prompt says "answer ONLY from the provided
context." If the answer isn't in the documents, the model says so.
This prevents hallucination. Tested: asking "What is the capital of
France?" returns "I don't have that information" — not "Paris."

---

## Main Project — Document Q&A Chatbot

A CLI chatbot where you load documents and have a full conversation
about them. Remembers what you asked earlier in the session. Refuses
to answer questions outside the knowledge base.

```bash
python chat_with_docs.py
```

**Example session:**
```
You: What is LangGraph?
Assistant: LangGraph is a library for building stateful multi-agent
applications. It models workflows as graphs where nodes are steps...

You: How does it relate to LangChain?
Assistant: Based on the documents, LangGraph is built on top of
LangChain and extends its capabilities by...

You: What is the capital of France?
Assistant: I don't have information about that in my knowledge base.
```

---

## Files

| File | What it does |
|------|-------------|
| `chat_with_docs.py` | Complete RAG chatbot — the main deliverable |
| `01_embeddings.py` | What embeddings are and why similar texts get similar vectors |
| `02_chromadb.py` | Storing and searching embeddings in ChromaDB |
| `03_chunking.py` | Splitting documents with overlap, why overlap matters |
| `04_rag_chain.py` | Complete RAG chain — retrieval + generation connected |

---

## Key Concepts

**Embeddings** — text converted to a list of numbers representing
meaning. Similar texts get similar numbers. This enables semantic
search — finding documents by meaning, not exact keywords.

**Chunking with overlap** — documents split into 300-char pieces with
50-char overlap. Without overlap, sentences at boundaries get cut in
half and lose context. With overlap, every chunk shares content with
its neighbour — no meaning is lost.

**ChromaDB** — a vector database. Stores embeddings and finds the
most similar ones to any query using L2 distance. Lower score = more
similar. Persists to disk so documents only need embedding once.

**Grounding** — forcing the model to answer only from retrieved
context. Implemented via system prompt. Prevents hallucination.

---

## Tech Stack

Python · LangChain · ChromaDB · Gemini API
LangChain Text Splitters · Google Embeddings (gemini-embedding-001)

---

## Setup

```bash
git clone https://github.com/ansharoraiitd/rag-pipeline
cd rag-pipeline
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your GEMINI_API_KEY to .env
python chat_with_docs.py
```