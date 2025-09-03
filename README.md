# ollama-with-rag-fastapi
📘 Ollama with RAG (FastAPI + PDF Q&A)

This project lets you upload a PDF and ask questions about it using Retrieval-Augmented Generation (RAG).
It uses Ollama for embeddings + LLMs, ChromaDB for vector search, and FastAPI for the API.

🚀 Features

Upload a PDF and convert it into searchable chunks.

Store embeddings in ChromaDB.
Ask natural language questions about the PDF.
Uses Ollama LLMs (e.g., llama3.1:8b) for answers.
Citations included with page numbers.

ollama pull llama3.1:8b
ollama pull mxbai-embed-large   # or nomic-embed-text

1. Run Ollama Locally using below command 
    ollama run llama3 its runs with api http://localhost:11434/api/generate

2. Install Dependencies
    pip install langchain langchain-community chromadb pypdf


3. Run the Api: 
    unicorn server:app --reload --port:8000

CURL Request

To upload PDF:
curl -X POST "http://127.0.0.1:8000/upload_pdf/" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/your.pdf"

To ask Question
curl -X POST "http://127.0.0.1:8000/ask/" \
  -H "accept: application/json" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "question=What is the meaning of number 7 in numerology?"


