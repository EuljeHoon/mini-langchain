class VectorStore:
    """Abstract base class for vector store implementations."""

    def insert(self, vector, metadata):
        """Store a vector with associated metadata.
        
        Args:
            vector: list[float] - the embedding vector
            metadata: dict - associated data (e.g. {"text": "..."})
        """
        raise NotImplementedError

    def search(self, query_vector, top_k=3):
        """Find the top-K most similar vectors.
        
        Args:
            query_vector: list[float] - the query embedding
            top_k: int - number of results to return
            
        Returns:
            list[dict] - metadata of the top-K matches, ordered by similarity
        """
        raise NotImplementedError

    def size(self):
        """Return the number of vectors stored."""
        raise NotImplementedError
