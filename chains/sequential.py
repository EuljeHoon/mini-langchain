from chains.base import TestChain

class SequentialChain(TestChain):
    def __init__(self, steps):
        self.steps = steps
    
    def invoke(self, input):
        result = input
        for step in self.steps:
            result = step.invoke(result)
        return result
    
    def __or__(self, other):
        return SequentialChain(self.steps + [other])
        