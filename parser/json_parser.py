import json
import re
from chains.base import TestChain


class JsonParser(TestChain):
    """Parses LLM output into a Python dict/list.
    
    Handles common LLM quirks:
    - Extracts JSON from markdown code blocks (```json ... ```)
    - Strips surrounding text before/after the JSON
    - Raises clear errors on invalid JSON
    
    Usage:
        parser = JsonParser()
        parser.invoke('{"name": "Kim", "age": 30}')  
        # -> {"name": "Kim", "age": 30}
        
        parser.invoke('Here is the result: ```json\n{"x": 1}\n```')
        # -> {"x": 1}
    """

    def invoke(self, input):
        """Parse a string into a Python dict or list.
        
        Args:
            input: str - LLM output containing JSON
            
        Returns:
            dict or list - parsed Python object
            
        Raises:
            ValueError - if no valid JSON found
        """
        if not isinstance(input, str):
            raise TypeError("JsonParser input must be a string")

        text = input.strip()

        # Try to extract JSON from markdown code block
        code_block = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if code_block:
            text = code_block.group(1).strip()

        # Try to find JSON object or array in the text
        json_match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
        if json_match:
            text = json_match.group(1)

        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse JSON: {e}\nInput was: {input[:200]}")
