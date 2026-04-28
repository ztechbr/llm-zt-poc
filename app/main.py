from fastapi import FastAPI
from ingest import load_pdf
from vector_store import build_vectorstore
from retriever import get_retriever
from llm import get_llm
from graph import build_graph

app = FastAPI()

docs = load_pdf("data/sample.pdf")
vs = build_vectorstore(docs)
retriever = get_retriever(vs)
llm = get_llm()

graph = build_graph(retriever, llm)

@app.post("/ask")
def ask(question: str):
    result = graph.invoke({"question": question})
    return {"answer": result["answer"]}
