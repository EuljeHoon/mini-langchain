import os
from dotenv import load_dotenv
from google import genai
from chains.base import TestChain

load_dotenv()


class GeminiLLM(TestChain):
    """Google Gemini LLM integration.
    
    Uses the Gemini API to generate text responses.
    Requires GEMINI_API_KEY in .env file.
    """

    def __init__(self, model="gemini-2.0-flash-lite"):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env file")

        self.client = genai.Client(api_key=api_key)
        self.model = model

    def invoke(self, input):
        """Send a prompt to Gemini and return the response.
        
        Args:
            input: str - the prompt to send
            
        Returns:
            str - Gemini's response text
        """
        if not isinstance(input, str):
            raise TypeError("Input must be a string")

        response = self.client.models.generate_content(
            model=self.model,
            contents=input
        )
        return response.text
