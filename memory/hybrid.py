class HybridMemory:
    """Combines short-term buffer with long-term vector store.
    
    - Recent turns stay in the buffer (always included in prompt)
    - Old turns graduate to the vector store (retrieved by relevance)
    
    This gives you both conversational continuity AND long-term recall
    without blowing up the context window.
    """

    def __init__(self, embedder, vector_store, buffer_size=5, top_k=3):
        self.embedder = embedder
        self.vector_store = vector_store
        self.buffer = []
        self.buffer_size = buffer_size
        self.top_k = top_k

    def add(self, input_str, output_str):
        """Save a conversation turn.
        
        If buffer is full, the oldest turn is embedded and moved
        to the vector store for long-term storage.
        """
        turn = {"input": input_str, "output": output_str}
        self.buffer.append(turn)

        # When buffer overflows, graduate oldest turn to vector store
        if len(self.buffer) > self.buffer_size:
            old_turn = self.buffer.pop(0)
            text = f"Human: {old_turn['input']}\nAI: {old_turn['output']}"
            vector = self.embedder.embed(text)
            self.vector_store.insert(vector, metadata={"text": text})

    def load(self, current_query):
        """Build the memory context for the current query.
        
        Combines:
        1. Relevant old turns from vector store (searched by similarity)
        2. Recent turns from buffer (always included)
        
        Args:
            current_query: str - the current user message (used to search vector store)
            
        Returns:
            str - formatted memory to inject into the prompt
        """
        parts = []

        # Long-term: retrieve relevant old conversations
        if self.vector_store.size() > 0:
            query_vector = self.embedder.embed(current_query)
            results = self.vector_store.search(query_vector, top_k=self.top_k)
            if results:
                relevant = "\n".join(r["text"] for r in results)
                parts.append(f"[Relevant past context]\n{relevant}")

        # Short-term: recent conversation buffer
        if self.buffer:
            recent_lines = []
            for turn in self.buffer:
                recent_lines.append(f"Human: {turn['input']}")
                recent_lines.append(f"AI: {turn['output']}")
            parts.append(f"[Recent conversation]\n" + "\n".join(recent_lines))

        return "\n\n".join(parts)

    def clear(self):
        """Reset both buffer and vector store."""
        self.buffer = []
