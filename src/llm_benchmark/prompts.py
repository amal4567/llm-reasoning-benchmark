
SYSTEM_PROMPT = """
You are participating in a reasoning benchmark.

Instructions:
- Read the question carefully.
- Solve the problem.
- Return only the final answer.
- Do not provide explanations.
- Do not use Markdown formatting.
"""


def build_prompt(question: str) -> str:
    """
    Build a standardized prompt for all LLMs.
    """
    return f"Question: {question}\nFinal answer:"
