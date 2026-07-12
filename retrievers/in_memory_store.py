import numpy as np
from retrievers.vector_store import VectorStore


class InMemoryVectorStore(VectorStore):
    """Default vector store that keeps everything in RAM.
    
    Uses NumPy for fast cosine similarity search.
    Good for development, testing, and small datasets.
    """

    def __init__(self):
        self.vectors = []    # list of numpy arrays
        self.metadata = []   # list of dicts, one per vector

    def insert(self, vector, metadata):
        """Store a vector with its metadata.
        
        Example:
            store.insert([0.1, 0.5, -0.3], {"text": "Hello world"})
        """
        self.vectors.append(np.array(vector))
        self.metadata.append(metadata)

    def search(self, query_vector, top_k=3):
        """Find the top-K most similar vectors using cosine similarity.
        
        Example:
            results = store.search([0.2, 0.4, -0.1], top_k=2)
            # returns: [{"text": "Hello world"}, {"text": "Hi there"}]
        """
        if len(self.vectors) == 0:
            return []

        query = np.array(query_vector)

        # Compute cosine similarity against all stored vectors
        scores = []
        for stored_vector in self.vectors:
            score = self._cosine_similarity(query, stored_vector)
            scores.append(score)

        # Get indices of top-K highest scores
        top_k = min(top_k, len(scores))
        top_indices = np.argsort(scores)[::-1][:top_k]

        # Return metadata for the top matches
        return [self.metadata[i] for i in top_indices]

    def size(self):
        """Return how many vectors are currently stored."""
        return len(self.vectors)

    def _cosine_similarity(self, a, b):
        """Compute cosine similarity between two vectors.
        
        Returns a value between -1 and 1:
          1  = identical direction
          0  = unrelated
         -1  = opposite direction
        """
        dot_product = np.dot(a, b)
        magnitude_a = np.linalg.norm(a)
        magnitude_b = np.linalg.norm(b)

        if magnitude_a == 0 or magnitude_b == 0:
            return 0.0

        return dot_product / (magnitude_a * magnitude_b)
