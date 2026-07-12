from agents import ReActAgent
from tools import Calculator, StringLength, StringReverse
from chains import TestChain


class FakeReActLLM(TestChain):
    """A fake LLM that simulates ReAct-style responses for testing.
    
    It detects keywords in the prompt and decides which tool to call,
    mimicking what a real LLM would do.
    """

    def __init__(self):
        self.call_count = 0

    def invoke(self, input):
        self.call_count += 1

        # On second call (after observation), extract result and give final answer
        if "Observation:" in input:
            # Find the last observation value
            lines = input.split("\n")
            observation = ""
            for line in lines:
                if line.strip().startswith("Observation:"):
                    observation = line.strip()[len("Observation:"):].strip()
            return f"Thought: I have the result.\nFinal Answer: {observation}"

        # Extract just the question line for keyword detection
        question_line = ""
        for line in input.split("\n"):
            if line.strip().startswith("Question:"):
                question_line = line.lower()
                break

        # Detect string-related questions
        if any(word in question_line for word in ["length", "long", "characters"]):
            return "Thought: I need to find the string length.\nAction: string_length\nAction Input: hello world"

        if any(word in question_line for word in ["reverse", "backwards"]):
            return "Thought: I need to reverse this string.\nAction: string_reverse\nAction Input: hello"

        # Detect math-related questions
        if any(word in question_line for word in ["calculate", "math", "multiply", "*", "+"]):
            return "Thought: I need to calculate this.\nAction: calculator\nAction Input: 25 * 4"

        # Default: just answer directly
        return "Thought: I can answer this directly.\nFinal Answer: I don't need any tools for this."


# Setup
tools = [Calculator(), StringLength(), StringReverse()]

# Test 1: Math question
print("=== Test 1: Math ===")
llm = FakeReActLLM()
agent = ReActAgent(llm=llm, tools=tools, max_iterations=5)
result = agent.run("Calculate 25 * 4")
print(f"Question: Calculate 25 * 4")
print(f"Answer: {result}\n")

# Test 2: String length
print("=== Test 2: String Length ===")
llm = FakeReActLLM()
agent = ReActAgent(llm=llm, tools=tools, max_iterations=5)
result = agent.run("How long is 'hello world'?")
print(f"Question: How long is 'hello world'?")
print(f"Answer: {result}\n")

# Test 3: No tool needed
print("=== Test 3: Direct Answer ===")
llm = FakeReActLLM()
agent = ReActAgent(llm=llm, tools=tools, max_iterations=5)
result = agent.run("What is your name?")
print(f"Question: What is your name?")
print(f"Answer: {result}")
