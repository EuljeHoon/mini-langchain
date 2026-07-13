"""
Real integration test using:
- Gemini LLM (Google AI)
- Gemini Embeddings (Google AI)
- ChromaDB (local vector store)
"""
from models import GeminiLLM, GeminiEmbedder
from retrievers import ChromaVectorStore
from prompts import PromptTemplate
from chains import RAGChain

# Setup real components
print("Initializing Gemini LLM...")
llm = GeminiLLM()

print("Initializing Gemini Embedder...")
embedder = GeminiEmbedder()

print("Initializing ChromaDB...")
store = ChromaVectorStore(collection_name="test_docs", persist_dir="./chroma_data")

# RAG prompt
prompt = PromptTemplate(
    "Answer the question based only on the following context.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)

# Create RAG chain
rag = RAGChain(embedder=embedder, vector_store=store, prompt=prompt, llm=llm, top_k=2)

# Add documents
print("\nAdding documents to knowledge base...")
rag.add_documents([
    "Mini-langchain is a Python framework for building LLM applications.",
    "It supports chains, memory, tools, agents, and RAG.",
    "The framework uses a pipe operator (|) to connect components.",
    "BufferMemory keeps the last N conversation turns.",
    "HybridMemory combines buffer with vector store for long-term recall.",
])
print(f"Stored {store.size()} documents in ChromaDB.\n")

# Query
print("=== RAG Query ===")
question = "What is mini-langchain?"
answer = rag.invoke(question)
print(f"Q: {question}")
print(f"A: {answer}\n")

print("=== RAG Query 2 ===")
question2 = "How does memory work in mini-langchain?"
answer2 = rag.invoke(question2)
print(f"Q: {question2}")
print(f"A: {answer2}\n")

# Simple LLM test
print("=== Direct LLM Test ===")
response = llm.invoke("Say hello in Korean, one sentence only.")
print(f"Gemini says: {response}")
