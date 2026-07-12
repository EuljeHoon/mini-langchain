from parser import JsonParser

p = JsonParser()

# Test 1: Plain JSON
result = p.invoke('{"name": "Kim", "age": 30}')
print(f"Test 1: {result}")
print(f"  name = {result['name']}, age = {result['age']}")

# Test 2: JSON inside markdown code block
result = p.invoke('Here is the answer:\n```json\n{"x": 1, "y": 2}\n```\nHope that helps!')
print(f"\nTest 2: {result}")
print(f"  x = {result['x']}")

# Test 3: JSON array in surrounding text
result = p.invoke('The items are: [1, 2, 3]')
print(f"\nTest 3: {result}")
print(f"  first item = {result[0]}")

# Test 4: Use in a chain with pipe operator
from prompts import PromptTemplate
from models import MockLLM

# Simulate: LLM returns JSON-like text
class JsonMockLLM(MockLLM):
    def invoke(self, input):
        return '{"topic": "RAG", "summary": "Retrieval Augmented Generation"}'

chain = PromptTemplate("Summarize {topic} as JSON") | JsonMockLLM() | JsonParser()
result = chain.invoke({"topic": "RAG"})
print(f"\nTest 4 (chain): {result}")
print(f"  topic = {result['topic']}, summary = {result['summary']}")
