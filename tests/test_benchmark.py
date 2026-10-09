import json

from llm_benchmark import benchmark

from llm_benchmark.models.base import (
    BaseLLM,
    LLMResponse,
)


# ============================================================
# FAKE MODEL
# ============================================================

class FakeLLM(BaseLLM):
    """
    Fake model used for unit testing.

    No real API request is performed.
    """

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


# ============================================================
# BENCHMARK TEST
# ============================================================

def test_benchmark_with_fake_model(
    monkeypatch,
    tmp_path,
):
    """
    Verify that the benchmark:

    - runs with a fake model
    - evaluates the answer correctly
    - creates the detailed results file
    - creates the summary file
    - calculates metrics correctly
    """

    # --------------------------------------------------------
    # Register fake model
    # --------------------------------------------------------

    monkeypatch.setitem(
        benchmark.PROVIDERS,
        "fake",
        FakeLLM,
    )

    # --------------------------------------------------------
    # Redirect results to temporary test directory
    # --------------------------------------------------------

    monkeypatch.setattr(
        benchmark,
        "RESULTS_PATH",
        tmp_path,
    )

    # --------------------------------------------------------
    # Run benchmark
    # --------------------------------------------------------

    results = benchmark.run_benchmark(
        provider="fake",
        limit=1,
    )

    # ========================================================
    # CHECK BENCHMARK RESULT
    # ========================================================

    assert len(results) == 1

    result = results[0]

    assert result["question_id"] == "M001"

    assert result["answer"] == "42"

    assert result["expected_answer"] == "42"

    assert result["normalized_answer"] == "42"

    assert result["normalized_expected"] == "42"

    assert result["correct"] is True

    assert result["status"] == "success"

    assert result["provider"] == "fake"

    assert result["model"] == "fake-model"

    # ========================================================
    # CHECK CREATED FILES
    # ========================================================

    files = list(
        tmp_path.glob("*.json")
    )

    # The benchmark now creates:
    #
    # 1. detailed results
    # 2. summary
    #
    assert len(files) == 2

    # --------------------------------------------------------
    # Find detailed results file
    # --------------------------------------------------------

    detailed_files = [
        file
        for file in files
        if "_summary_" not in file.name
    ]

    # --------------------------------------------------------
    # Find summary file
    # --------------------------------------------------------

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

    # ========================================================
    # CHECK SUMMARY JSON
    # ========================================================

    with open(
        summary_path,
        encoding="utf-8",
    ) as file:

        summary = json.load(
            file
        )

    assert summary["provider"] == "fake"

    assert summary["model"] == "fake-model"

    assert summary["total_questions"] == 1

    assert summary["successful_requests"] == 1

    assert summary["failed_requests"] == 0

    assert summary["correct_answers"] == 1

    assert summary["incorrect_answers"] == 0

    assert summary["accuracy"] == 100.0

    assert summary["api_success_rate"] == 100.0

    assert (
        summary["overall_completion_accuracy"]
        == 100.0
    )

    assert summary["average_latency"] == 0.01

    assert summary["average_input_tokens"] == 20

    assert summary["average_output_tokens"] == 2
