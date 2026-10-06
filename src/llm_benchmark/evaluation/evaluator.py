import re
from typing import Optional


def normalize_answer(answer: Optional[str]) -> str:
    """
    Normalize an answer before comparing it
    with the expected answer.
    """

    if answer is None:
        return ""

    normalized = str(answer).strip().lower()

    # Remove surrounding whitespace
    normalized = " ".join(normalized.split())

    # Remove simple final punctuation
    normalized = re.sub(r"[.!?]+$", "", normalized)

    return normalized


def is_correct(
    predicted_answer: Optional[str],
    expected_answer: Optional[str],
) -> bool:
    """
    Compare the model answer with the expected answer
    after normalization.
    """

    predicted = normalize_answer(predicted_answer)
    expected = normalize_answer(expected_answer)

    if not predicted or not expected:
        return False

    return predicted == expected
