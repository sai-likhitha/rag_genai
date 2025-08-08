from langchain.chat_models import ChatOpenAI
from langchain.chains import
from langchain.schema import HumanMessage, AIMessage, SystemMessage 
from langchain.prompts import ChatPromptTemplate

def gen_ai_response(question):
    llm=ChatOpenAI
    prompt=ChatPromptTemplate.from_messages(
        [
            SystemMessage(content="You are a helpful assistant."),
            HumanMessage(content=question)
        ]
    )
    response = llm(prompt)
    return response                                 