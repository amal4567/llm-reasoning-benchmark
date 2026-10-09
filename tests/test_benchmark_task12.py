"""Offline tests for dataset selection, parallel execution, and resume."""
import json
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import pytest

from llm_benchmark import benchmark


@dataclass
class FakeResponse:
    provider: str
    model: str
    answer: str
    latency: float = 0.01
    input_tokens: int = 5
    output_tokens: int = 1


class FakeModel:
    model = "fake-model"
    calls = []
    lock = Lock()

    def generate(self, system_prompt, user_prompt):
        with self.lock:
            self.calls.append(user_prompt)
        time.sleep(0.005)
        return FakeResponse(provider="fake", model=self.model, answer="42")


@pytest.fixture
def environment(tmp_path, monkeypatch):
    dataset_dir = tmp_path / "datasets" / "raw"
    dataset_dir.mkdir(parents=True)
    questions = [
        {"id": f"M{i:03d}", "category": "mathematics", "difficulty": "easy",
         "question": f"What is question {i}? Answer with an integer.", "expected_answer": "42"}
        for i in range(1, 7)
    ]
    for name in ("pilot", "final"):
        (dataset_dir / f"{name}_questions.json").write_text(
            json.dumps(questions), encoding="utf-8")
    monkeypatch.setattr(benchmark, "BASE_DIR", tmp_path)
    monkeypatch.setattr(benchmark, "RESULTS_PATH", tmp_path / "results")
    monkeypatch.setitem(benchmark.PROVIDERS, "fake", FakeModel)
    FakeModel.calls = []
    return tmp_path


def test_final_parallel_all_questions(environment):
    results = benchmark.run_benchmark(
        "fake", limit=6, dataset="final", concurrency=3)
    assert len(results) == 6
    assert all(r["correct"] for r in results)
    assert [r["question_id"]
            for r in results] == [f"M{i:03d}" for i in range(1, 7)]
    summaries = list(
        (environment / "results").glob("fake_final_summary_*.json"))
    assert len(summaries) == 1
    assert json.loads(summaries[0].read_text())["completed"] is True


def test_pilot_checkpoint_name_is_preserved(environment):
    assert benchmark.get_checkpoint_path(
        "gemini", "pilot").name == "gemini_checkpoint.json"
    assert benchmark.get_checkpoint_path(
        "gemini", "final").name == "gemini_final_checkpoint.json"


def test_resume_skips_completed_questions(environment):
    path = benchmark.get_checkpoint_path("fake", "final")
    benchmark.save_checkpoint(path, "fake", "fake-model", 6, 0, [
        {"question_id": "M001", "category": "mathematics", "status": "success", "correct": True,
         "latency": 0.01, "input_tokens": 5, "output_tokens": 1}
    ], dataset="final")
    results = benchmark.run_benchmark(
        "fake", limit=6, dataset="final", concurrency=2, resume=True)
    assert len(results) == 6
    assert len(FakeModel.calls) == 5
    assert not path.exists()


def test_invalid_concurrency(environment):
    with pytest.raises(ValueError):
        benchmark.run_benchmark("fake", concurrency=0)


def test_dataset_separation(environment):
    benchmark.run_benchmark("fake", limit=2, dataset="pilot")
    benchmark.run_benchmark("fake", limit=2, dataset="final")
    names = {p.name for p in (
        environment / "results").glob("*_summary_*.json")}
    assert any(name.startswith("fake_summary_") for name in names)
    assert any(name.startswith("fake_final_summary_") for name in names)
