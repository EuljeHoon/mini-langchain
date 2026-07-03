class TestChain:
    def invoke(self, input):
        raise NotImplementedError
    
    def __or__(self, other):
        from chains.sequential import SequentialChain
        return SequentialChain([self, other])