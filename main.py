from typing import List, TypedDict
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Loads instantly from disk once before the loop starts
vectorstore = FAISS.load_local(
    "faiss_index", 
    embeddings, 
    allow_dangerous_deserialization=True
)
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 6, "fetch_k": 20}
)

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

class Status(TypedDict):
    message: str
    doc: List[Document]
    answers: str

def retrieve(state: Status):
    q = state["message"]
    return {"doc": retriever.invoke(q)}

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Answer only from the context provided; if you don't know the answer, say 'I don't know'."),
    ("human", "question: {message}\n\ncontext: {context}"),
])

def generate_answer(state: Status):
    docs = state["doc"]
    context = "\n\n".join([d.page_content for d in docs])
    out = (prompt | llm).invoke({"message": state["message"], "context": context})
    return {"answers": out.content}

# Build and compile the LangGraph workflow
builder = StateGraph(Status)
builder.add_node("retrieve", retrieve)
builder.add_node("generate_answer", generate_answer)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate_answer")
builder.add_edge("generate_answer", END)

graph = builder.compile()

# Interactive Q&A loop
print("Interactive Q&A ready! Type 'exit' or 'quit' to stop.\n")

while True:
    user_query = input("Ask a question: ").strip()
    
    if not user_query:
        continue
    if user_query.lower() in {"exit", "quit"}:
        print("Goodbye!")
        break

    result = graph.invoke({"message": user_query})
    print(f"\nAnswer:\n{result['answers']}\n")
    print("-" * 50)