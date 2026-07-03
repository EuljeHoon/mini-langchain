from chains.base import TestChain

class PromptTemplate(TestChain):
    def __init__(self, template):
        self.template = template
    
    def invoke(self, input):
        if not isinstance(input, dict):
            raise TypeError("PromptTemplate input must be dict")
        
        try:
            return self.template.format(**input)
        except KeyError as e:
            raise ValueError(f"Missing prompt variable: {e}")

