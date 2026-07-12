from chains.base import TestChain


class ConversationChain(TestChain):
    """A chain with automatic memory integration.
    
    Flow:
    1. Load conversation history from memory
    2. Insert history + current input into prompt
    3. Call LLM
    4. Save response to memory
    5. Return result
    """

    def __init__(self, prompt, llm, memory, parser=None):
        """
        Args:
            prompt: PromptTemplate - must contain {history} and {input} variables
            llm: LLM model (MockLLM, etc.)
            memory: BufferMemory or HybridMemory
            parser: output parser (optional)
        """
        self.prompt = prompt
        self.llm = llm
        self.memory = memory
        self.parser = parser

    def invoke(self, input_str):
        """Run one turn of conversation.
        
        Args:
            input_str: str - the user's current message
            
        Returns:
            str - the LLM's response
        """
        # 1. Load conversation history from memory
        if hasattr(self.memory, 'load') and callable(self.memory.load):
            # HybridMemory requires current_query
            try:
                history = self.memory.load(input_str)
            except TypeError:
                # BufferMemory takes no arguments
                history = self.memory.load()
        else:
            history = ""

        # 2. Insert history + input into prompt
        formatted_prompt = self.prompt.invoke({
            "history": history,
            "input": input_str
        })

        # 3. Call LLM
        response = self.llm.invoke(formatted_prompt)

        # 4. Apply parser (if provided)
        if self.parser:
            response = self.parser.invoke(response)

        # 5. Save to memory
        self.memory.add(input_str, response)

        return response
