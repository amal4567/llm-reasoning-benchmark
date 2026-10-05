
import json

from llm_benchmark import benchmark
from llm_benchmark.models.base import LLMResponse


class FakeLLM:

    def __init__(self):
        self.model = "fake-model"

    def generate(self, system_prompt, user_prompt):

        return LLMResponse(
            provider="fake",
            model="fake-model",
            answer="42",
            latency=0.01,
            input_tokens=20,
            output_tokens=2
        )


def test_benchmark_with_fake_model(
    monkeypatch,
    tmp_path
):

    monkeypatch.setitem(
        benchmark.PROVIDERS,
        "fake",
        FakeLLM
    )

    monkeypatch.setattr(
        benchmark,
        "RESULTS_PATH",
        tmp_path
    )

    results = benchmark.run_benchmark(
        provider="fake",
        limit=1
    )

    assert len(results) == 1

    assert results[0]["answer"] == "42"

    assert results[0]["status"] == "success"

    files = list(tmp_path.glob("*.json"))

    assert len(files) == 1

    with open(files[0], encoding="utf-8") as file:
        saved = json.load(file)

    assert saved[0]["provider"] == "fake"
