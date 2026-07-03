from chains.base import TestChain

class StringParser(TestChain):
    def invoke(self, input):
        return str(input)