from chains.base import TestChain

class MockLLM(TestChain):
    def invoke(self, input):
        if not isinstance(input, str):
            raise TypeError("Input must be a string")
        
        return f"[Mock LLM response]\n{input}"