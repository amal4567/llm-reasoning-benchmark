from llm_benchmark.evaluation.evaluator import (
    normalize_answer,
    is_correct,
)


def test_normalize_answer():
    assert normalize_answer("  42  ") == "42"
    assert normalize_answer("YES.") == "yes"
    assert normalize_answer("  New   York  ") == "new york"


def test_none_answer():
    assert normalize_answer(None) == ""


def test_correct_answer():
    assert is_correct("42", "42") is True
    assert is_correct("YES.", "yes") is True


def test_incorrect_answer():
    assert is_correct("41", "42") is False
    assert is_correct("No", "Yes") is False


def test_empty_answer_is_incorrect():
    assert is_correct("", "42") is False
    assert is_correct(None, "42") is False
