from tools.base import Tool


class Calculator(Tool):
    """A tool that performs math calculations.
    
    Usage:
        calc = Calculator()
        calc.run("2 + 3 * 4")  -> "14"
        calc.run("100 / 3")    -> "33.333..."
    """

    name = "calculator"
    description = "Use this when you need to perform math calculations. Input: math expression (e.g. '2 + 3 * 4')"

    def run(self, input_str):
        """Evaluate a math expression and return the result.
        
        Only allows numbers and basic operators for safety.
        """
        allowed_chars = set("0123456789+-*/.() ")
        if not all(c in allowed_chars for c in input_str):
            return "Error: input contains disallowed characters."

        try:
            result = eval(input_str)
            return str(result)
        except Exception as e:
            return f"Calculation error: {e}"
