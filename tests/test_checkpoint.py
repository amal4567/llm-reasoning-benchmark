import json

from llm_benchmark import benchmark
from llm_benchmark.models.base import LLMResponse


# ============================================================
# FAKE MODEL
# ============================================================

class FakeCheckpointLLM:
    """
    Fake LLM used to test checkpoint/resume
    without calling a real API.
    """

    def __init__(self):
        self.model = "fake-checkpoint-model"
        self.calls = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMResponse:
        self.calls.append(
            user_prompt
        )

        return LLMResponse(
            provider="fake",
            model=self.model,
            answer="42",
            latency=0.1,
            input_tokens=10,
            output_tokens=1,
        )


# ============================================================
# GET COMPLETED QUESTION IDS
# ============================================================

def test_get_completed_question_ids():
    """
    Only successful questions should be considered
    completed.
    """

    results = [
        {
            "question_id": "M001",
            "status": "success",
        },
        {
            "question_id": "M002",
            "status": "error",
        },
        {
            "question_id": "M003",
            "status": "empty",
        },
    ]

    completed = (
        benchmark.get_completed_question_ids(
            results
        )
    )

    assert completed == {
        "M001"
    }


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def test_save_checkpoint(
    tmp_path,
):
    """
    A checkpoint should be written correctly
    to disk.
    """

    checkpoint_path = (
        tmp_path
        / "checkpoints"
        / "fake_checkpoint.json"
    )

    results = [
        {
            "question_id": "M001",
            "status": "success",
            "answer": "42",
        }
    ]

    benchmark.save_checkpoint(
        checkpoint_path=checkpoint_path,
        provider="fake",
        model_name="fake-model",
        limit=10,
        delay=2.0,
        results=results,
    )

    assert checkpoint_path.exists()

    with open(
        checkpoint_path,
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    assert data["provider"] == "fake"

    assert data["model"] == "fake-model"

    assert data["limit"] == 10

    assert data["delay_seconds"] == 2.0

    assert data["results"] == results

    assert "updated_at" in data


# ============================================================
# LOAD CHECKPOINT
# ============================================================

def test_load_checkpoint(
    tmp_path,
):
    """
    An existing checkpoint should be loaded
    correctly.
    """

    checkpoint_path = (
        tmp_path
        / "checkpoint.json"
    )

    checkpoint_data = {
        "provider": "fake",
        "model": "fake-model",
        "limit": 5,
        "delay_seconds": 1.0,
        "results": [
            {
                "question_id": "M001",
                "status": "success",
            }
        ],
    }

    with open(
        checkpoint_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            checkpoint_data,
            file,
        )

    loaded = (
        benchmark.load_checkpoint(
            checkpoint_path
        )
    )

    assert loaded == checkpoint_data


# ============================================================
# REMOVE CHECKPOINT
# ============================================================

def test_remove_checkpoint(
    tmp_path,
):
    """
    remove_checkpoint should delete an existing
    checkpoint.
    """

    checkpoint_path = (
        tmp_path
        / "checkpoint.json"
    )

    checkpoint_path.write_text(
        "{}",
        encoding="utf-8",
    )

    assert checkpoint_path.exists()

    benchmark.remove_checkpoint(
        checkpoint_path
    )

    assert not checkpoint_path.exists()


# ============================================================
# REMOVE MISSING CHECKPOINT
# ============================================================

def test_remove_missing_checkpoint(
    tmp_path,
):
    """
    Removing a checkpoint that does not exist
    should not raise an exception.
    """

    checkpoint_path = (
        tmp_path
        / "missing.json"
    )

    benchmark.remove_checkpoint(
        checkpoint_path
    )

    assert not checkpoint_path.exists()


# ============================================================
# RESUME INTEGRATION TEST
# ============================================================

def test_resume_skips_successful_questions(
    tmp_path,
    monkeypatch,
):
    """
    Integration test for checkpoint/resume.

    M001 already exists as a successful result
    inside the checkpoint.

    When resume=True, the benchmark must skip M001
    and only execute M002.
    """

    fake_model = FakeCheckpointLLM()

    fake_questions = [
        {
            "id": "M001",
            "category": "mathematics",
            "question": "What is 20 + 22?",
            "expected_answer": "42",
        },
        {
            "id": "M002",
            "category": "mathematics",
            "question": "What is 21 + 21?",
            "expected_answer": "42",
        },
    ]

    fake_results_path = (
        tmp_path
        / "results"
    )

    checkpoint_path = (
        fake_results_path
        / "checkpoints"
        / "fake_checkpoint.json"
    )

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    existing_result = {
        "question_id": "M001",
        "category": "mathematics",
        "question": "What is 20 + 22?",
        "expected_answer": "42",
        "timestamp": "2026-01-01T00:00:00+00:00",
        "provider": "fake",
        "model": "fake-checkpoint-model",
        "answer": "42",
        "latency": 0.1,
        "input_tokens": 10,
        "output_tokens": 1,
        "status": "success",
        "normalized_answer": "42",
        "normalized_expected": "42",
        "correct": True,
    }

    checkpoint_data = {
        "provider": "fake",
        "model": "fake-checkpoint-model",
        "limit": 2,
        "delay_seconds": 0.0,
        "updated_at": "2026-01-01T00:00:00+00:00",
        "results": [
            existing_result
        ],
    }

    with open(
        checkpoint_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            checkpoint_data,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Fake provider
    # --------------------------------------------------------

    monkeypatch.setitem(
        benchmark.PROVIDERS,
        "fake",
        lambda: fake_model,
    )

    # --------------------------------------------------------
    # Fake dataset
    # --------------------------------------------------------

    monkeypatch.setattr(
        benchmark,
        "load_dataset",
        lambda path: fake_questions,
    )

    # --------------------------------------------------------
    # Temporary results directory
    # --------------------------------------------------------

    monkeypatch.setattr(
        benchmark,
        "RESULTS_PATH",
        fake_results_path,
    )

    # --------------------------------------------------------
    # Temporary checkpoint path
    # --------------------------------------------------------

    monkeypatch.setattr(
        benchmark,
        "get_checkpoint_path",
        lambda provider: checkpoint_path,
    )

    # --------------------------------------------------------
    # Run resume
    # --------------------------------------------------------

    results = benchmark.run_benchmark(
        provider="fake",
        limit=2,
        delay=0.0,
        resume=True,
    )

    # --------------------------------------------------------
    # Assertions
    # --------------------------------------------------------

    assert len(
        fake_model.calls
    ) == 1

    assert (
        "What is 21 + 21?"
        in fake_model.calls[0]
    )

    assert (
        "What is 20 + 22?"
        not in fake_model.calls[0]
    )

    assert len(results) == 2

    question_ids = {
        result["question_id"]
        for result in results
    }

    assert question_ids == {
        "M001",
        "M002",
    }

    assert all(
        result["status"] == "success"
        for result in results
    )

    assert all(
        result["correct"] is True
        for result in results
    )

    # Benchmark is now fully completed,
    # therefore the checkpoint should be removed.

    assert not checkpoint_path.exists()


# ============================================================
# FAILED QUESTION SHOULD BE RETRIED
# ============================================================

def test_resume_retries_failed_question(
    tmp_path,
    monkeypatch,
):
    """
    A failed question stored in a checkpoint
    must be executed again during resume.
    """

    fake_model = FakeCheckpointLLM()

    fake_questions = [
        {
            "id": "M001",
            "category": "mathematics",
            "question": "What is 20 + 22?",
            "expected_answer": "42",
        },
        {
            "id": "M002",
            "category": "mathematics",
            "question": "What is 21 + 21?",
            "expected_answer": "42",
        },
    ]

    fake_results_path = (
        tmp_path
        / "results"
    )

    checkpoint_path = (
        fake_results_path
        / "checkpoints"
        / "fake_checkpoint.json"
    )

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    successful_result = {
        "question_id": "M001",
        "category": "mathematics",
        "question": "What is 20 + 22?",
        "expected_answer": "42",
        "timestamp": "2026-01-01T00:00:00+00:00",
        "provider": "fake",
        "model": "fake-checkpoint-model",
        "answer": "42",
        "latency": 0.1,
        "input_tokens": 10,
        "output_tokens": 1,
        "status": "success",
        "normalized_answer": "42",
        "normalized_expected": "42",
        "correct": True,
    }

    failed_result = {
        "question_id": "M002",
        "category": "mathematics",
        "question": "What is 21 + 21?",
        "expected_answer": "42",
        "timestamp": "2026-01-01T00:00:01+00:00",
        "provider": "fake",
        "model": "fake-checkpoint-model",
        "answer": None,
        "latency": None,
        "input_tokens": None,
        "output_tokens": None,
        "status": "error",
        "normalized_answer": "",
        "normalized_expected": "42",
        "correct": False,
        "error": "HTTPError",
        "http_status": 503,
    }

    checkpoint_data = {
        "provider": "fake",
        "model": "fake-checkpoint-model",
        "limit": 2,
        "delay_seconds": 0.0,
        "updated_at": "2026-01-01T00:00:00+00:00",
        "results": [
            successful_result,
            failed_result,
        ],
    }

    with open(
        checkpoint_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            checkpoint_data,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Fake provider
    # --------------------------------------------------------

    monkeypatch.setitem(
        benchmark.PROVIDERS,
        "fake",
        lambda: fake_model,
    )

    # --------------------------------------------------------
    # Fake dataset
    # --------------------------------------------------------

    monkeypatch.setattr(
        benchmark,
        "load_dataset",
        lambda path: fake_questions,
    )

    # --------------------------------------------------------
    # Temporary results directory
    # --------------------------------------------------------

    monkeypatch.setattr(
        benchmark,
        "RESULTS_PATH",
        fake_results_path,
    )

    # --------------------------------------------------------
    # Temporary checkpoint path
    # --------------------------------------------------------

    monkeypatch.setattr(
        benchmark,
        "get_checkpoint_path",
        lambda provider: checkpoint_path,
    )

    # --------------------------------------------------------
    # Resume benchmark
    # --------------------------------------------------------

    results = benchmark.run_benchmark(
        provider="fake",
        limit=2,
        delay=0.0,
        resume=True,
    )

    # --------------------------------------------------------
    # Assertions
    # --------------------------------------------------------

    # M001 was successful before,
    # therefore it must NOT be called again.
    #
    # M002 failed before,
    # therefore it MUST be called again.

    assert len(
        fake_model.calls
    ) == 1

    assert (
        "What is 21 + 21?"
        in fake_model.calls[0]
    )

    assert len(results) == 2

    question_ids = [
        result["question_id"]
        for result in results
    ]

    assert question_ids.count(
        "M001"
    ) == 1

    assert question_ids.count(
        "M002"
    ) == 1

    m002_result = next(
        result
        for result in results
        if result["question_id"]
        == "M002"
    )

    assert (
        m002_result["status"]
        == "success"
    )

    assert (
        m002_result["answer"]
        == "42"
    )

    assert (
        m002_result["correct"]
        is True
    )

    # The old failed M002 record must not remain
    # duplicated in the final results.

    assert all(
        result["status"] == "success"
        for result in results
    )

    # Everything is now completed,
    # so the checkpoint must disappear.

    assert not checkpoint_path.exists()
