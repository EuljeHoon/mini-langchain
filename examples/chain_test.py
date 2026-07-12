from prompts import PromptTemplate
from models import MockLLM
from parser import StringParser

chain = PromptTemplate("Tell me about {topic}") | MockLLM() | StringParser()

result = chain.invoke({"topic": "RAG"})
print(result)
