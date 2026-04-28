from langchain.chat_models import ChatOpenAI

def get_llm():
    return ChatOpenAI(
        base_url="http://localhost:8000/v1",
        api_key="local-key",
        model="local-model",
        temperature=0
    )
