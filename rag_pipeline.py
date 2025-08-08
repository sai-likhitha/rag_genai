import os
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import OpenAI
from langchain.chains import RetrievalQA
from langchain.text_splitter import CharacterTextSplitter

# 1. Document ingestion (sample docs)
documents = [
    "The Eiffel Tower is located in Paris.",
    "The Great Wall of China is visible from space.",
    "The capital of Japan is Tokyo."
]

# 2. Split documents
splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=0)
splits = splitter.create_documents(documents)

# 3. Embedding generation
embeddings = OpenAIEmbeddings()

# 4. Vector store (FAISS)
db = FAISS.from_documents(splits, embeddings)

# 5. Retrieval
retriever = db.as_retriever()

# 6. LLM-based answer generation
llm = OpenAI(temperature=0)
qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# 7. Simple CLI
if __name__ == "__main__":
    print("RAG Pipeline Demo. Ask a question (type 'exit' to quit):")
    while True:
        query = input("Q: ")
        if query.lower() == 'exit':
            break
        answer = qa.run(query)
        print(f"A: {answer}\n")
