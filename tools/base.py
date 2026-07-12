class Tool:
    """Tool interface.
    
    All tools must inherit from this class and implement:
    - name: tool identifier (used by Agent to select)
    - description: what the tool does (used by Agent to decide when to use it)
    - run(input): actual execution
    """

    name = ""
    description = ""

    def run(self, input_str):
        """Execute the tool.
        
        Args:
            input_str: str - input to pass to the tool
            
        Returns:
            str - execution result
        """
        raise NotImplementedError
