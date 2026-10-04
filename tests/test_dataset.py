
import json

from llm_benchmark.config import BASE_DIR


DATASET_FILE = (
    BASE_DIR / "datasets/raw/pilot_questions.json"
)


def load_dataset():
    with open(DATASET_FILE, encoding="utf-8") as file:
        return json.load(file)


def test_dataset_not_empty():
    questions = load_dataset()

    assert len(questions) > 0


def test_unique_ids():
    questions = load_dataset()

    ids = [q["id"] for q in questions]

    assert len(ids) == len(set(ids))


def test_required_fields():
    questions = load_dataset()

    required = {
        "id",
        "category",
        "difficulty",
        "question",
        "expected_answer"
    }

    for question in questions:
        assert required.issubset(question.keys())
        assert all(
            isinstance(question[field], str)
            and question[field].strip()
            for field in required
        )


def test_categories():
    questions = load_dataset()

    allowed_categories = {
        "mathematics",
        "logic",
        "commonsense"
    }

    for question in questions:
        assert question["category"] in allowed_categories
