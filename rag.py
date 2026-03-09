import ollama
import faiss
import numpy as np

# -------------------------
# DOCUMENT LOADER
# -------------------------
with open("gas.txt", "r", encoding="utf-8") as f:
    text = f.read()

# -------------------------
# TEXT SPLITTER
# -------------------------
def split_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks


chunks = split_text(text)
print("Split into", len(chunks), "chunks")

# -------------------------
# EMBEDDINGS
# -------------------------
def get_embedding(text):

    response = ollama.embed(
        model="nomic-embed-text:latest",
        input=text
    )

    return np.array(response["embeddings"][0], dtype="float32")


vectors = [get_embedding(chunk) for chunk in chunks]

# -------------------------
# VECTOR DATABASE (FAISS)
# -------------------------
dimension = len(vectors[0])

index = faiss.IndexFlatL2(dimension)

index.add(np.array(vectors))

print("Vector database created")


# -------------------------
# RAG QUERY FUNCTION
# -------------------------
def query_rag(question):

    q_vector = get_embedding(question)

    D, I = index.search(np.array([q_vector]), 3)

    context = " ".join([chunks[i] for i in I[0]])

    prompt = f"""
You are a helpful assistant.
Answer ONLY using the context below.

Context:
{context}

Question:
{question}
"""

    resp = ollama.chat(
        model="tinyllama:latest",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    answer = resp["message"]["content"]

    return answer


# -------------------------
# CONTINUOUS CHAT LOOP
# -------------------------
while True:

    question = input("\nAsk your question (type 'exit' to quit): ")

    if question.lower() == "exit":
        print("Chat ended.")
        break

    answer = query_rag(question)

    print("\nAnswer:\n")
    print(answer)