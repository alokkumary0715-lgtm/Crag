from typing import List, TypedDict
import time

# main.py
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Loads instantly from disk instead of re-processing the PDF
vectorstore = FAISS.load_local(
    "faiss_index", 
    embeddings, 
    allow_dangerous_deserialization=True
)
retriever = vectorstore.as_retriever()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# --- Write your LangGraph CRAG nodes and edges below ---

