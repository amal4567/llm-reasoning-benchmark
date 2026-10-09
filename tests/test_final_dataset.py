import json
import re
from collections import Counter
from pathlib import Path

import pytest

DATASET_PATH = Path(__file__).resolve(
).parents[1] / 'datasets' / 'raw' / 'final_questions.json'
CATEGORIES = {'mathematics': 'M', 'logic': 'L', 'commonsense': 'C'}
DIFFICULTIES = {'easy': 10, 'medium': 20, 'hard': 20}
REQUIRED_FIELDS = {'id', 'category',
                   'difficulty', 'question', 'expected_answer'}


@pytest.fixture(scope='module')
def questions():
    with DATASET_PATH.open(encoding='utf-8') as file:
        data = json.load(file)
    assert isinstance(data, list)
    return data


def test_exactly_150_questions(questions):
    assert len(questions) == 150


def test_required_fields_and_nonempty_strings(questions):
    for item in questions:
        assert set(item) == REQUIRED_FIELDS
        assert all(isinstance(item[key], str) and item[key].strip()
                   for key in REQUIRED_FIELDS)


def test_unique_ids_and_questions(questions):
    ids = [item['id'] for item in questions]
    texts = [' '.join(item['question'].casefold().split())
             for item in questions]
    assert len(ids) == len(set(ids))
    assert len(texts) == len(set(texts))


def test_category_and_difficulty_distribution(questions):
    counts = Counter((item['category'], item['difficulty'])
                     for item in questions)
    assert set(item['category'] for item in questions) == set(CATEGORIES)
    assert set(item['difficulty'] for item in questions) == set(DIFFICULTIES)
    for category in CATEGORIES:
        for difficulty, expected_count in DIFFICULTIES.items():
            assert counts[(category, difficulty)] == expected_count


def test_complete_sequential_ids(questions):
    for category, prefix in CATEGORIES.items():
        actual = {item['id']
                  for item in questions if item['category'] == category}
        expected = {f'{prefix}{number:03}' for number in range(1, 51)}
        assert actual == expected


def test_questions_have_explicit_answer_format(questions):
    for item in questions:
        assert '?' in item['question'] or item['question'].endswith('.')
        assert len(item['expected_answer']) <= 25


def test_no_pilot_question_reuse(questions):
    pilot_path = DATASET_PATH.with_name('pilot_questions.json')
    if not pilot_path.exists():
        pytest.skip('Pilot dataset is not present at the expected path')
    pilot = json.loads(pilot_path.read_text(encoding='utf-8'))
    pilot_texts = {' '.join(item['question'].casefold().split())
                   for item in pilot}
    final_texts = {' '.join(item['question'].casefold().split())
                   for item in questions}
    assert not pilot_texts.intersection(final_texts)
