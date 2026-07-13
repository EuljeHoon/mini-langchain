import chromadb
from retrievers.vector_store import VectorStore


class ChromaVectorStore(VectorStore):
    """ChromaDB vector store adapter.
    
    Stores vectors on disk (persists between runs).
    No API key needed - runs locally.
    """

    def __init__(self, collection_name="default", persist_dir="./chroma_data"):
        """
        Args:
            collection_name: str - name of the collection
            persist_dir: str - directory to store data on disk
        """
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        self._id_counter = self.collection.count()

    def insert(self, vector, metadata):
        """Store a vector with associated metadata.
        
        Args:
            vector: list[float] - the embedding vector
            metadata: dict - associated data (must contain "text" key)
        """
        self._id_counter += 1
        self.collection.add(
            embeddings=[vector],
            documents=[metadata.get("text", "")],
            metadatas=[metadata],
            ids=[str(self._id_counter)]
        )

    def search(self, query_vector, top_k=3):
        """Find the top-K most similar vectors.
        
        Args:
            query_vector: list[float] - the query embedding
            top_k: int - number of results to return
            
        Returns:
            list[dict] - metadata of the top-K matches
        """
        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, self.collection.count())
        )

        return [
            {"text": doc}
            for doc in results["documents"][0]
        ]

    def size(self):
        """Return the number of vectors stored."""
        return self.collection.count()
