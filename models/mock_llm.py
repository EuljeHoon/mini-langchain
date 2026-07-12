from chains.base import TestChain


class MockLLM(TestChain):
    def invoke(self, input):
        if not isinstance(input, str):
            raise TypeError("Input must be a string")
        
        # Extract the last line from the prompt to generate a response
        lines = input.strip().split("\n")
        last_input = lines[-1] if lines else input
        return f"[MockLLM] Response to '{last_input}'"
