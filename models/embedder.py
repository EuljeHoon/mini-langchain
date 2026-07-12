import hashlib


class Embedder:
    """Abstract base class for embedding models."""

    def embed(self, text):
        """Convert text to a vector.
        
        Args:
            text: str - the input text to embed
            
        Returns:
            list[float] - the embedding vector
        """
        raise NotImplementedError


class MockEmbedder(Embedder):
    """Deterministic fake embedder for testing.
    
    Produces a consistent vector for the same input text
    using a hash function. No API calls needed.
    """

    def __init__(self, dimensions=128):
        self.dimensions = dimensions

    def embed(self, text):
        """Generate a deterministic pseudo-vector from text.
        
        Same text always produces the same vector,
        different text produces different vectors.
        """
        hash_bytes = hashlib.sha256(text.encode()).digest()

        # Expand hash to fill desired dimensions
        expanded = hash_bytes
        while len(expanded) < self.dimensions * 4:
            expanded += hashlib.sha256(expanded).digest()

        # Convert bytes to floats between -1 and 1
        vector = []
        for i in range(self.dimensions):
            byte_val = expanded[i]
            vector.append((byte_val / 127.5) - 1.0)

        return vector
