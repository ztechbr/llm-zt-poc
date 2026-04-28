from langgraph.graph import StateGraph
from typing import TypedDict

class State(TypedDict):
    question: str
    context: str
    answer: str

def build_graph(retriever, llm):

    def retrieve(state):
        docs = retriever.get_relevant_documents(state["question"])
        context = "\n".join([d.page_content for d in docs])
        return {"context": context}

    def generate(state):
        prompt = f'''
        Contexto:
        {state['context']}

        Pergunta:
        {state['question']}
        '''

        response = llm.invoke(prompt)
        return {"answer": response.content}

    def validate(state):
        if len(state["answer"]) < 10:
            return {"answer": "Resposta insuficiente"}
        return state

    graph = StateGraph(State)

    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("validate", validate)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "validate")

    return graph.compile()
