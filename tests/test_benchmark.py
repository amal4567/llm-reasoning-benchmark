import json

from llm_benchmark import benchmark

from llm_benchmark.models.base import (
    BaseLLM,
    LLMResponse,
)


class FakeLLM(BaseLLM):
    model = "fake-model"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMResponse:

        return LLMResponse(
            provider="fake",
            model=self.model,
            answer="42",
            latency=0.01,
            input_tokens=20,
            output_tokens=2,
        )


def test_benchmark_with_fake_model(
    monkeypatch,
    tmp_path,
):
    # ========================================================
    # USE FAKE MODEL
    # ========================================================

    monkeypatch.setitem(
        benchmark.PROVIDERS,
        "fake",
        FakeLLM,
    )

    # ========================================================
    # USE TEMPORARY RESULTS DIRECTORY
    # ========================================================

    monkeypatch.setattr(
        benchmark,
        "RESULTS_PATH",
        tmp_path,
    )

    # ========================================================
    # RUN ONE QUESTION
    # ========================================================

    results = benchmark.run_benchmark(
        provider="fake",
        limit=1,
    )

    # ========================================================
    # CHECK DETAILED RESULT
    # ========================================================

    assert len(results) == 1

    result = results[0]

    assert result["question_id"] == "M001"

    assert result["category"] == "mathematics"

    assert result["answer"] == "42"

    assert result["expected_answer"] == "42"

    assert result["normalized_answer"] == "42"

    assert result["normalized_expected"] == "42"

    assert result["correct"] is True

    assert result["status"] == "success"

    assert result["provider"] == "fake"

    assert result["model"] == "fake-model"

    # ========================================================
    # CHECK GENERATED FILES
    # ========================================================

    files = list(
        tmp_path.glob("*.json")
    )

    assert len(files) == 2

    detailed_files = [
        file
        for file in files
        if "_summary_" not in file.name
    ]

    summary_files = [
        file
        for file in files
        if "_summary_" in file.name
    ]

    assert len(detailed_files) == 1

    assert len(summary_files) == 1

    detailed_path = detailed_files[0]

    summary_path = summary_files[0]

    # ========================================================
    # CHECK DETAILED JSON
    # ========================================================

    with open(
        detailed_path,
        encoding="utf-8",
    ) as file:

        detailed_data = json.load(
            file
        )

    assert len(detailed_data) == 1

    assert (
        detailed_data[0]["answer"]
        == "42"
    )

    assert (
        detailed_data[0]["correct"]
        is True
    )

    assert (
        detailed_data[0]["status"]
        == "success"
    )

    assert (
        detailed_data[0]["category"]
        == "mathematics"
    )

    # ========================================================
    # CHECK GLOBAL SUMMARY
    # ========================================================

    with open(
        summary_path,
        encoding="utf-8",
    ) as file:

        summary = json.load(
            file
        )

    assert summary["provider"] == "fake"

    assert (
        summary["model"]
        == "fake-model"
    )

    assert (
        summary["total_questions"]
        == 1
    )

    assert (
        summary["successful_requests"]
        == 1
    )

    assert (
        summary["failed_requests"]
        == 0
    )

    assert (
        summary["correct_answers"]
        == 1
    )

    assert (
        summary["incorrect_answers"]
        == 0
    )

    assert (
        summary["accuracy"]
        == 100.0
    )

    assert (
        summary["api_success_rate"]
        == 100.0
    )

    assert (
        summary[
            "overall_completion_accuracy"
        ]
        == 100.0
    )

    assert (
        summary["average_latency"]
        == 0.01
    )

    assert (
        summary["average_input_tokens"]
        == 20
    )

    assert (
        summary["average_output_tokens"]
        == 2
    )

    # ========================================================
    # CHECK CATEGORY SUMMARY
    # ========================================================

    assert "by_category" in summary

    assert (
        "mathematics"
        in summary["by_category"]
    )

    mathematics = (
        summary["by_category"][
            "mathematics"
        ]
    )

    assert (
        mathematics["total_questions"]
        == 1
    )

    assert (
        mathematics[
            "successful_requests"
        ]
        == 1
    )

    assert (
        mathematics["failed_requests"]
        == 0
    )

    assert (
        mathematics["correct_answers"]
        == 1
    )

    assert (
        mathematics["incorrect_answers"]
        == 0
    )

    assert (
        mathematics["accuracy"]
        == 100.0
    )

    assert (
        mathematics["api_success_rate"]
        == 100.0
    )

    assert (
        mathematics[
            "overall_completion_accuracy"
        ]
        == 100.0
    )

    assert (
        mathematics["average_latency"]
        == 0.01
    )

    assert (
        mathematics[
            "average_input_tokens"
        ]
        == 20
    )

    assert (
        mathematics[
            "average_output_tokens"
        ]
        == 2
    )
