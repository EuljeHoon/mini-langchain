class BufferMemory:
    """Short-term memory that keeps the last N conversation turns.
    
    Turns older than max_turns are discarded (lost forever).
    Use HybridMemory if you want old turns saved to a vector store instead.
    """

    def __init__(self, max_turns=5):
        self.history = []
        self.max_turns = max_turns

    def add(self, input_str, output_str):
        """Save a conversation turn (user input + AI response).
        
        If buffer is full, the oldest turn is dropped.
        """
        self.history.append({"input": input_str, "output": output_str})

        if len(self.history) > self.max_turns:
            self.history.pop(0)

    def load(self):
        """Return all buffered turns as a formatted string.
        
        This is what gets injected into the prompt.
        """
        if not self.history:
            return ""

        lines = []
        for turn in self.history:
            lines.append(f"Human: {turn['input']}")
            lines.append(f"AI: {turn['output']}")

        return "\n".join(lines)

    def clear(self):
        """Reset memory."""
        self.history = []
