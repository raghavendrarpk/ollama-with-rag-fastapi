from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse
import os, shutil

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader, PyMuPDFLoader, UnstructuredPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough

app = FastAPI()

# Constants
CHROMA_DIR = "chroma_db"
EMBED_MODEL = "mxbai-embed-large"   # better quality embeddings
LLM_MODEL = "llama3.1:8b"           # or try "mixtral:8x7b"

embeddings = OllamaEmbeddings(model=EMBED_MODEL)
llm = ChatOllama(model=LLM_MODEL, temperature=0.5)

# Global retriever (set after PDF upload)
retriever = None

# Prompt (numerology-aware)
prompt = ChatPromptTemplate.from_template(
    """You are an expert numerology assistant. 
Use the provided document context to answer questions about numerology concepts, numbers, methods, and interpretations.

Instructions:
- Only use information that appears in the context below.
- If the answer is not in the context, reply: "I don’t know from the document."
- Provide clear, structured explanations.
- Always give citations as (page N).

Context:
{context}

Question: {question}

Answer:"""
)

# Helper to format docs
def format_docs(docs):
    out = []
    for d in docs:
        page = d.metadata.get("page", None)
        out.append(f"(page {page+1}) {d.page_content}" if page is not None else d.page_content)
    return "\n\n---\n\n".join(out)

# Define the RAG chain
rag_chain = (
    {"context": lambda q: retriever.get_relevant_documents(q) if retriever else [],
     "question": RunnablePassthrough()}
    | prompt
    | llm
)

# PDF Upload Endpoint
@app.post("/upload_pdf/")
async def upload_pdf(file: UploadFile):
    global retriever

    # Clear old DB
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)

    # Save uploaded PDF temporarily
    file_path = f"temp_{file.filename}"
    with open(file_path, "wb") as f:
        f.write(await file.read())

    # Try multiple loaders
    docs = []
    try:
        docs = PyPDFLoader(file_path).load()
    except Exception:
        try:
            docs = PyMuPDFLoader(file_path).load()
        except Exception:
            docs = UnstructuredPDFLoader(file_path, mode="elements").load()

    # Ensure page metadata
    for i, d in enumerate(docs):
        if "page" not in d.metadata:
            d.metadata["page"] = i

    # Split text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(docs)

    # Build vector DB
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})

    return {"status": "PDF processed", "chunks": len(chunks)}

# Question Answering Endpoint
@app.post("/ask/")
async def ask_question(question: str = Form(...)):
    if retriever is None:
        return JSONResponse(status_code=400, content={"error": "No PDF uploaded yet."})
    
    answer = rag_chain.invoke(question)
    return {"question": question, "answer": answer.content}
