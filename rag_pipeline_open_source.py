from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os
os.environ["TRANSFORMERS_NO_TF"] = "1"

from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
# ...rest of your code...

# 1. Document ingestion (sample docs)
documents = [
    "The Eiffel Tower is located in Paris.",
    "The Great Wall of China is visible from space.",
    "The capital of Japan is Tokyo."
]

# 2. Embedding generation using open-source model
embedder = SentenceTransformer('all-MiniLM-L6-v2')
doc_embeddings = embedder.encode(documents)

# 3. Simple retrieval (cosine similarity)
def retrieve(query, documents, doc_embeddings, embedder, top_k=1):
    query_emb = embedder.encode([query])[0]
    similarities = [float(torch.nn.functional.cosine_similarity(
        torch.tensor(query_emb), torch.tensor(doc_emb), dim=0)) for doc_emb in doc_embeddings]
    top_indices = sorted(range(len(similarities)), key=lambda i: similarities[i], reverse=True)[:top_k]
    return [documents[i] for i in top_indices]

# 4. LLM-based answer generation using HuggingFace Llama (or similar)
llm_model = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # Small, open-source model
print("Loading LLM... (first time may take a while)")
tokenizer = AutoTokenizer.from_pretrained(llm_model)
model = AutoModelForCausalLM.from_pretrained(llm_model)

def generate_answer(context, question):
    prompt = f"Context: {context}\nQuestion: {question}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=50)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

if __name__ == "__main__":
    print("Open-Source RAG Pipeline Demo. Ask a question (type 'exit' to quit):")
    while True:
        query = input("Q: ")
        if query.lower() == 'exit':
            break
        retrieved_docs = retrieve(query, documents, doc_embeddings, embedder)
        context = " ".join(retrieved_docs)
        answer = generate_answer(context, query)
        print(f"A: {answer}\n")
