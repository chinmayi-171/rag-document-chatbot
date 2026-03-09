RAG Document Chatbot

This project implements a Retrieval-Augmented Generation (RAG) chatbot using Python, Ollama, and FAISS.

The system reads a text document, converts it into embeddings, stores them in a vector database, retrieves relevant content based on user queries, and generates answers using a local language model.

Technologies Used
- Python
- Ollama
- FAISS
- TinyLLaMA
- Nomic Embed Text

How It Works
1. Load document (gas.txt)
2. Split text into chunks
3. Generate embeddings
4. Store embeddings in FAISS vector database
5. Retrieve relevant chunks
6. Send context to LLM
7. Generate answer

Run the Project

Install dependencies:

pip install ollama faiss-cpu numpy

Run:

python rag.py

Then ask questions about the document.
