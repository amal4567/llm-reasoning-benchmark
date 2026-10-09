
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
    Original exact-match evaluation.
    Preserved for reproducibility.
    """

    predicted = normalize_answer(predicted_answer)
    expected = normalize_answer(expected_answer)

    if not predicted or not expected:
        return False

    return predicted == expected


def is_correct_with_units(
    predicted_answer: Optional[str],
    expected_answer: Optional[str],
) -> bool:
    """
    Secondary evaluation allowing simple units
    after a correct numeric answer.

    Examples:
        80 km/h vs 80 -> True
        70 liters vs 70 -> True
        16 hours vs 16 -> True
        75 km/h vs 80 -> False
    """

    if is_correct(predicted_answer, expected_answer):
        return True

    predicted = normalize_answer(predicted_answer)
    expected = normalize_answer(expected_answer)

    if not predicted or not expected:
        return False

    # Only apply this rule to numeric expected answers.
    numeric_pattern = r"-?\d+(?:\.\d+)?"

    if not re.fullmatch(numeric_pattern, expected):
        return False

    unit_pattern = (
        r"(?:km/h|km|m/s|meters?|liters?|litres?|"
        r"hours?|minutes?|seconds?|kg|grams?)"
    )

    pattern = rf"({numeric_pattern})\s+{unit_pattern}"

    match = re.fullmatch(pattern, predicted)

    if not match:
        return False

    return match.group(1) == expected
