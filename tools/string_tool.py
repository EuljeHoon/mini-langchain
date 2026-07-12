from tools.base import Tool


class StringLength(Tool):
    """A tool that returns the length of a string."""

    name = "string_length"
    description = "Use this when you need to find the length of a string. Input: a string"

    def run(self, input_str):
        return str(len(input_str))


class StringReverse(Tool):
    """A tool that reverses a string."""

    name = "string_reverse"
    description = "Use this when you need to reverse a string. Input: a string"

    def run(self, input_str):
        return input_str[::-1]
