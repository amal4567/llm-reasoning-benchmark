"""Scientific-review regression checks for the final reasoning dataset."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL_PATH = ROOT / 'datasets' / 'raw' / 'final_questions.json'
PILOT_PATH = ROOT / 'datasets' / 'raw' / 'pilot_questions.json'


def load_questions(path):
    return json.loads(path.read_text(encoding='utf-8'))


def test_reviewed_dataset_structure():
    questions = load_questions(FINAL_PATH)
    assert len(questions) == 150
    assert len({q['id'] for q in questions}) == 150
    assert len({q['question'].strip().casefold() for q in questions}) == 150
    for category, prefix in [('mathematics', 'M'), ('logic', 'L'), ('commonsense', 'C')]:
        group = [q for q in questions if q['category'] == category]
        assert len(group) == 50
        assert [q['id'] for q in group] == [
            f'{prefix}{i:03d}' for i in range(1, 51)]
        assert Counter(q['difficulty'] for q in group) == {
            'easy': 10, 'medium': 20, 'hard': 20}
        for q in group:
            assert all(isinstance(q.get(key), str) and q[key].strip() for key in (
                'id', 'category', 'difficulty', 'question', 'expected_answer'))


def test_no_pilot_question_reuse():
    if not PILOT_PATH.exists():
        return
    pilot = {q['question'].strip().casefold()
             for q in load_questions(PILOT_PATH)}
    final = {q['question'].strip().casefold()
             for q in load_questions(FINAL_PATH)}
    assert not (pilot & final)


def test_revised_logic_reference_answers():
    questions = {q['id']: q for q in load_questions(FINAL_PATH)}
    expected = {'L033': 'B', 'L037': 'C', 'L038': 'D',
                'L041': 'C', 'L043': 'D', 'L048': 'B', 'L050': 'dog'}
    for qid, answer in expected.items():
        assert questions[qid]['expected_answer'] == answer


def test_revised_mathematics_reference_answer():
    questions = {q['id']: q for q in load_questions(FINAL_PATH)}
    assert questions['M038']['expected_answer'] == '12'
    assert 12 * (12 + 3) == 180


def test_answer_options_for_revised_commonsense():
    questions = {q['id']: q for q in load_questions(FINAL_PATH)}
    for i in range(11, 51):
        q = questions[f'C{i:03d}']
        assert q['expected_answer'].casefold(
        ) in q['question'].casefold(), q['id']
