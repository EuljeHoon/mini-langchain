from prompts import PromptTemplate
from models import MockLLM
from memory import BufferMemory
from chains import ConversationChain

# Conversation prompt (must contain {history} and {input})
prompt = PromptTemplate(
    "Previous conversation:\n{history}\n\nUser: {input}\nAI:"
)

# Create memory + chain
memory = BufferMemory(max_turns=3)
chain = ConversationChain(prompt=prompt, llm=MockLLM(), memory=memory)

# Simulate conversation
print("=== Conversation Start ===\n")

response1 = chain.invoke("What is RAG?")
print(f"User: What is RAG?")
print(f"AI: {response1}\n")

response2 = chain.invoke("Give me an example")
print(f"User: Give me an example")
print(f"AI: {response2}\n")

response3 = chain.invoke("Thanks")
print(f"User: Thanks")
print(f"AI: {response3}\n")

print("=== Current Memory ===")
print(memory.load())
