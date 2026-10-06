import json
from collections import Counter
from pathlib import Path


BASE_DIR = Path(
    __file__
).resolve().parents[1]

DATASET_PATH = (
    BASE_DIR
    / "datasets"
    / "raw"
    / "pilot_questions.json"
)


def load_dataset():
    with open(
        DATASET_PATH,
        encoding="utf-8",
    ) as file:
        return json.load(file)


def test_dataset_is_not_empty():
    dataset = load_dataset()

    assert len(dataset) > 0


def test_dataset_has_exactly_30_questions():
    dataset = load_dataset()

    assert len(dataset) == 30


def test_question_ids_are_unique():
    dataset = load_dataset()

    question_ids = [
        question["id"]
        for question in dataset
    ]

    assert len(question_ids) == len(
        set(question_ids)
    )


def test_required_fields_exist():
    dataset = load_dataset()

    required_fields = {
        "id",
        "category",
        "question",
        "expected_answer",
    }

    for question in dataset:
        assert required_fields.issubset(
            question.keys()
        )


def test_required_fields_are_not_empty():
    dataset = load_dataset()

    for question in dataset:
        assert question["id"].strip()
        assert question["category"].strip()
        assert question["question"].strip()

        assert str(
            question["expected_answer"]
        ).strip()


def test_categories_are_valid():
    dataset = load_dataset()

    valid_categories = {
        "mathematics",
        "logic",
        "commonsense",
    }

    for question in dataset:
        assert (
            question["category"]
            in valid_categories
        )


def test_categories_are_balanced():
    dataset = load_dataset()

    category_counts = Counter(
        question["category"]
        for question in dataset
    )

    assert category_counts == {
        "mathematics": 10,
        "logic": 10,
        "commonsense": 10,
    }


def test_id_prefix_matches_category():
    dataset = load_dataset()

    expected_prefixes = {
        "mathematics": "M",
        "logic": "L",
        "commonsense": "C",
    }

    for question in dataset:
        expected_prefix = (
            expected_prefixes[
                question["category"]
            ]
        )

        assert question[
            "id"
        ].startswith(
            expected_prefix
        )


def test_question_texts_are_unique():
    dataset = load_dataset()

    question_texts = [
        question["question"].strip().lower()
        for question in dataset
    ]

    assert len(
        question_texts
    ) == len(
        set(question_texts)
    )
