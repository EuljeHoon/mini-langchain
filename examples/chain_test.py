import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prompts.prompt_template import PromptTemplate
from models.mock_llm import MockLLM
from parser.string_parser import StringParser

chain = PromptTemplate("Tell me about {topic}") | MockLLM() | StringParser()

result = chain.invoke({"topic": "RAG"})
print(result)