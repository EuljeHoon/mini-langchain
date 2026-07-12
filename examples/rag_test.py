from models import MockLLM, MockEmbedder
from retrievers import InMemoryVectorStore
from prompts import PromptTemplate
from chains import RAGChain

# Setup
embedder = MockEmbedder(dimensions=64)
store = InMemoryVectorStore()
prompt = PromptTemplate(
    "Answer the question based on the following context:\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)
llm = MockLLM()

# Create RAG chain
rag = RAGChain(embedder=embedder, vector_store=store, prompt=prompt, llm=llm, top_k=2)

# Add documents (knowledge base)
rag.add_documents([
    "Annual leave is 15 days per year.",
    "Sick leave requires a separate application.",
    "Remote work is allowed up to 3 days per week.",
    "The office is located in Seoul, Gangnam district.",
    "Lunch break is from 12:00 to 13:00.",
])

print(f"Knowledge base: {store.size()} documents stored\n")

# Query
print("=== Query 1 ===")
answer = rag.invoke("How many vacation days do I get?")
print(f"Q: How many vacation days do I get?")
print(f"A: {answer}\n")

print("=== Query 2 ===")
answer = rag.invoke("Where is the office?")
print(f"Q: Where is the office?")
print(f"A: {answer}\n")

print("=== Query 3 (dict input) ===")
answer = rag.invoke({"question": "Can I work from home?"})
print(f"Q: Can I work from home?")
print(f"A: {answer}")
