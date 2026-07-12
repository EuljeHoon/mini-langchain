"""
Integration test - runs all components together in one scenario.

Flow:
1. Chain pipeline (PromptTemplate | LLM | Parser)
2. RAG (add documents, search, answer)
3. Memory (buffer stores turns, hybrid graduates to vector store)
4. Agent (picks tools, executes, returns answer)
5. JSON Parser (structured output from chain)

If all pass, the framework works end-to-end.
"""

from prompts import PromptTemplate
from models import MockLLM, MockEmbedder
from parser import StringParser, JsonParser
from chains import TestChain, SequentialChain, ConversationChain, RAGChain
from memory import BufferMemory, HybridMemory
from retrievers import InMemoryVectorStore
from agents import ReActAgent
from tools import Calculator, StringLength, StringReverse

passed = 0
failed = 0


def test(name, condition):
    global passed, failed
    if condition:
        print(f"  [PASS] {name}")
        passed += 1
    else:
        print(f"  [FAIL] {name}")
        failed += 1


# ============================================================
print("\n=== 1. Chain Pipeline ===")
# ============================================================

chain = PromptTemplate("Tell me about {topic}") | MockLLM() | StringParser()
result = chain.invoke({"topic": "RAG"})

test("Chain returns a string", isinstance(result, str))
test("Chain result is not empty", len(result) > 0)


# ============================================================
print("\n=== 2. RAG Chain ===")
# ============================================================

embedder = MockEmbedder(dimensions=64)
store = InMemoryVectorStore()
rag_prompt = PromptTemplate(
    "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
)
rag = RAGChain(
    embedder=embedder,
    vector_store=store,
    prompt=rag_prompt,
    llm=MockLLM(),
    top_k=2
)

rag.add_documents([
    "Python was created by Guido van Rossum.",
    "JavaScript runs in the browser.",
    "Rust focuses on memory safety.",
])

test("Documents stored correctly", store.size() == 3)

answer = rag.invoke("Who created Python?")
test("RAG returns an answer", isinstance(answer, str) and len(answer) > 0)

answer_dict = rag.invoke({"question": "Tell me about Rust"})
test("RAG accepts dict input", isinstance(answer_dict, str) and len(answer_dict) > 0)


# ============================================================
print("\n=== 3. Buffer Memory ===")
# ============================================================

buf = BufferMemory(max_turns=2)
buf.add("Hello", "Hi there")
buf.add("How are you?", "I'm good")
buf.add("What's up?", "Not much")

loaded = buf.load()
test("Buffer keeps max_turns only", "Hello" not in loaded)
test("Buffer has recent turns", "What's up?" in loaded and "How are you?" in loaded)

buf.clear()
test("Buffer clear works", buf.load() == "")


# ============================================================
print("\n=== 4. Hybrid Memory ===")
# ============================================================

embedder2 = MockEmbedder(dimensions=64)
store2 = InMemoryVectorStore()
hybrid = HybridMemory(embedder=embedder2, vector_store=store2, buffer_size=2, top_k=1)

hybrid.add("What is RAG?", "Retrieval Augmented Generation")
hybrid.add("What is Python?", "A programming language")
hybrid.add("What are vectors?", "Arrays of numbers")

test("Old turn graduated to vector store", store2.size() == 1)
test("Buffer has 2 recent turns", len(hybrid.buffer) == 2)

memory_context = hybrid.load("Tell me about RAG")
test("Hybrid load returns context", len(memory_context) > 0)
test("Hybrid includes relevant past", "RAG" in memory_context)
test("Hybrid includes recent turns", "vectors" in memory_context)


# ============================================================
print("\n=== 5. Conversation Chain ===")
# ============================================================

conv_prompt = PromptTemplate("History:\n{history}\n\nUser: {input}\nAI:")
conv_memory = BufferMemory(max_turns=3)
conv = ConversationChain(prompt=conv_prompt, llm=MockLLM(), memory=conv_memory)

r1 = conv.invoke("Hello")
r2 = conv.invoke("How are you?")

test("Conversation returns response", isinstance(r1, str) and len(r1) > 0)
test("Memory records turns", len(conv_memory.history) == 2)
test("Memory contains first turn", conv_memory.history[0]["input"] == "Hello")


# ============================================================
print("\n=== 6. Tools ===")
# ============================================================

calc = Calculator()
sl = StringLength()
sr = StringReverse()

test("Calculator works", calc.run("10 + 5") == "15")
test("Calculator handles division", calc.run("100 / 4") == "25.0")
test("Calculator rejects bad input", "Error" in calc.run("import os"))
test("StringLength works", sl.run("hello") == "5")
test("StringReverse works", sr.run("hello") == "olleh")


# ============================================================
print("\n=== 7. Agent (ReAct) ===")
# ============================================================

class TestReActLLM(TestChain):
    """Fake LLM for agent testing."""
    def invoke(self, input):
        if "Observation:" in input:
            lines = input.split("\n")
            obs = ""
            for line in lines:
                if line.strip().startswith("Observation:"):
                    obs = line.strip()[len("Observation:"):].strip()
            return f"Thought: Got it.\nFinal Answer: {obs}"

        question_line = ""
        for line in input.split("\n"):
            if line.strip().startswith("Question:"):
                question_line = line.lower()
                break

        if "calculate" in question_line or "math" in question_line:
            return "Thought: Need math.\nAction: calculator\nAction Input: 7 * 8"
        if "reverse" in question_line:
            return "Thought: Need reverse.\nAction: string_reverse\nAction Input: world"

        return "Thought: I know this.\nFinal Answer: 42"


agent = ReActAgent(llm=TestReActLLM(), tools=[calc, sl, sr], max_iterations=5)

test("Agent uses calculator", agent.run("Calculate 7 * 8") == "56")
test("Agent uses string_reverse", agent.run("Reverse 'world'") == "dlrow")
test("Agent answers directly", agent.run("What is the meaning of life?") == "42")


# ============================================================
print("\n=== 8. JSON Parser ===")
# ============================================================

jp = JsonParser()

test("Parses plain JSON", jp.invoke('{"a": 1}') == {"a": 1})
test("Parses JSON array", jp.invoke('[1, 2, 3]') == [1, 2, 3])
test("Extracts from code block", jp.invoke('```json\n{"x": 5}\n```') == {"x": 5})
test("Extracts from surrounding text", jp.invoke('Result: {"y": 10} done') == {"y": 10})

try:
    jp.invoke("not json at all {{{")
    test("Raises on invalid JSON", False)
except ValueError:
    test("Raises on invalid JSON", True)


# ============================================================
print("\n" + "=" * 50)
print(f"RESULTS: {passed} passed, {failed} failed, {passed + failed} total")
if failed == 0:
    print("ALL TESTS PASSED")
else:
    print(f"WARNING: {failed} test(s) failed!")
print("=" * 50)
