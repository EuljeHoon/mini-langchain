from models import MockEmbedder
from retrievers import InMemoryVectorStore
from memory import BufferMemory, HybridMemory

# --- Test BufferMemory ---
print("=== BufferMemory (max 3 turns) ===")
buf = BufferMemory(max_turns=3)
buf.add("What is RAG?", "RAG is retrieval augmented generation.")
buf.add("How does it work?", "It retrieves relevant docs then generates answers.")
buf.add("Give an example", "A chatbot that searches your docs before answering.")
buf.add("What about fine-tuning?", "Fine-tuning trains the model on your data.")

print(buf.load())
print(f"\n(Oldest turn about RAG was dropped - only 3 turns kept)\n")

# --- Test HybridMemory ---
print("=== HybridMemory (buffer=2, top_k=1) ===")
embedder = MockEmbedder(dimensions=64)
store = InMemoryVectorStore()
hybrid = HybridMemory(embedder=embedder, vector_store=store, buffer_size=2, top_k=1)

hybrid.add("What is RAG?", "RAG is retrieval augmented generation.")
hybrid.add("How does Python work?", "Python is an interpreted language.")
hybrid.add("Tell me about vectors", "Vectors are arrays of numbers.")

print(f"Vector store size: {store.size()}")
print(f"\nMemory for query 'explain RAG':")
print(hybrid.load("explain RAG"))
