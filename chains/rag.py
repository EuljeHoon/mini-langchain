from chains.base import TestChain


class RAGChain(TestChain):
    """Retrieval-Augmented Generation chain.
    
    Combines vector search with LLM generation:
    1. Embed the query
    2. Search vector store for relevant documents
    3. Inject documents + query into prompt
    4. LLM generates answer based on retrieved context
    """

    def __init__(self, embedder, vector_store, prompt, llm, top_k=3):
        """
        Args:
            embedder: Embedder - converts text to vectors
            vector_store: VectorStore - stores and searches document vectors
            prompt: PromptTemplate - must contain {context} and {question} variables
            llm: LLM model
            top_k: int - number of documents to retrieve
        """
        self.embedder = embedder
        self.vector_store = vector_store
        self.prompt = prompt
        self.llm = llm
        self.top_k = top_k

    def add_document(self, text):
        """Add a document to the knowledge base.
        
        Args:
            text: str - document content to store
        """
        vector = self.embedder.embed(text)
        self.vector_store.insert(vector, metadata={"text": text})

    def add_documents(self, texts):
        """Add multiple documents at once.
        
        Args:
            texts: list[str] - list of document contents
        """
        for text in texts:
            self.add_document(text)

    def invoke(self, input):
        """Answer a question using retrieved documents.
        
        Args:
            input: str or dict - the question (str) or {"question": str}
            
        Returns:
            str - LLM's answer based on retrieved context
        """
        # Accept both string and dict input
        if isinstance(input, dict):
            question = input.get("question", "")
        else:
            question = input

        # 1. Retrieve relevant documents
        query_vector = self.embedder.embed(question)
        results = self.vector_store.search(query_vector, top_k=self.top_k)

        # 2. Build context from retrieved documents
        if results:
            context = "\n".join(f"- {r['text']}" for r in results)
        else:
            context = "(No relevant documents found)"

        # 3. Format prompt with context + question
        formatted = self.prompt.invoke({
            "context": context,
            "question": question
        })

        # 4. Generate answer
        response = self.llm.invoke(formatted)

        return response
