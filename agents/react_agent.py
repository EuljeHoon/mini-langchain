class ReActAgent:
    """An agent that uses the ReAct (Reasoning + Acting) loop.
    
    The agent receives a question, decides which tool to use,
    observes the result, and repeats until it can give a final answer.
    
    Loop:
        Thought → Action → Observation → ... → Final Answer
    """

    def __init__(self, llm, tools, max_iterations=5):
        """
        Args:
            llm: LLM model that parses prompts and decides actions
            tools: list[Tool] - available tools the agent can use
            max_iterations: int - max loops before forcing a final answer
        """
        self.llm = llm
        self.tools = {tool.name: tool for tool in tools}
        self.max_iterations = max_iterations

    def _build_tool_descriptions(self):
        """Build a string describing all available tools for the LLM."""
        descriptions = []
        for name, tool in self.tools.items():
            descriptions.append(f"- {name}: {tool.description}")
        return "\n".join(descriptions)

    def _build_prompt(self, question, history):
        """Build the full ReAct prompt with question and action history.
        
        The prompt instructs the LLM to respond in a specific format:
            Thought: (reasoning about what to do)
            Action: tool_name
            Action Input: input for the tool
        Or:
            Thought: (reasoning)
            Final Answer: the final response
        """
        tool_desc = self._build_tool_descriptions()

        prompt = f"""Answer the following question using the available tools.

Available tools:
{tool_desc}

Response format (choose one):
Option A - Use a tool:
    Thought: your reasoning
    Action: tool_name
    Action Input: input for the tool

Option B - Give final answer:
    Thought: your reasoning
    Final Answer: your final response

Question: {question}

{history}"""
        return prompt

    def _parse_llm_output(self, output):
        """Parse the LLM's response to extract action or final answer.
        
        Returns:
            dict with either:
            - {"type": "action", "tool": str, "input": str}
            - {"type": "final", "answer": str}
            - {"type": "error", "message": str}
        """
        lines = output.strip().split("\n")

        for i, line in enumerate(lines):
            line = line.strip()

            if line.startswith("Final Answer:"):
                answer = line[len("Final Answer:"):].strip()
                return {"type": "final", "answer": answer}

            if line.startswith("Action:"):
                tool_name = line[len("Action:"):].strip()

                # Look for Action Input on the next line
                action_input = ""
                for next_line in lines[i + 1:]:
                    next_line = next_line.strip()
                    if next_line.startswith("Action Input:"):
                        action_input = next_line[len("Action Input:"):].strip()
                        break

                return {"type": "action", "tool": tool_name, "input": action_input}

        return {"type": "error", "message": "Could not parse LLM output"}

    def run(self, question):
        """Run the agent loop until a final answer is reached.
        
        Args:
            question: str - the user's question
            
        Returns:
            str - the final answer
        """
        history = ""

        for i in range(self.max_iterations):
            # Build prompt and call LLM
            prompt = self._build_prompt(question, history)
            llm_output = self.llm.invoke(prompt)

            # Parse the response
            parsed = self._parse_llm_output(llm_output)

            if parsed["type"] == "final":
                return parsed["answer"]

            elif parsed["type"] == "action":
                tool_name = parsed["tool"]
                tool_input = parsed["input"]

                # Execute the tool
                if tool_name in self.tools:
                    observation = self.tools[tool_name].run(tool_input)
                else:
                    observation = f"Error: tool '{tool_name}' not found"

                # Append to history for next iteration
                history += f"Thought: (reasoning)\n"
                history += f"Action: {tool_name}\n"
                history += f"Action Input: {tool_input}\n"
                history += f"Observation: {observation}\n\n"

            else:
                return f"Agent error: {parsed['message']}"

        return "Agent stopped: max iterations reached."
