import os
from dotenv import load_dotenv
from google import genai
from models.embedder import Embedder

load_dotenv()


class GeminiEmbedder(Embedder):
    """Google Gemini Embedding integration.
    
    Uses Gemini's embedding model to convert text to vectors.
    Requires GEMINI_API_KEY in .env file.
    """

    def __init__(self, model="gemini-embedding-001"):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env file")

        self.client = genai.Client(api_key=api_key)
        self.model = model

    def embed(self, text):
        """Convert text to a vector using Gemini embeddings.
        
        Args:
            text: str - the input text to embed
            
        Returns:
            list[float] - the embedding vector (768 dimensions)
        """
        result = self.client.models.embed_content(
            model=self.model,
            contents=text
        )
        return result.embeddings[0].values
