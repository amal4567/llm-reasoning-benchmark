
import json
import argparse
import requests

from pathlib import Path
from dataclasses import asdict
from datetime import datetime, timezone

from llm_benchmark.config import (
    BASE_DIR,
    RESULTS_PATH,
    GEMINI_MODEL,
    QWEN_MODEL,
    GPT_OSS_MODEL
)

from llm_benchmark.prompts import (
    SYSTEM_PROMPT,
    build_prompt
)

from llm_benchmark.models.gemini_model import GeminiModel
from llm_benchmark.models.groq_model import GroqModel


# MODEL REGISTRY

PROVIDERS = {

    "gemini": lambda: GeminiModel(
        model=GEMINI_MODEL
    ),

    "qwen": lambda: GroqModel(
        model=QWEN_MODEL
    ),

    "gpt-oss": lambda: GroqModel(
        model=GPT_OSS_MODEL
    )
}


def load_dataset(path: Path):

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def run_benchmark(provider, limit=1):

    if provider not in PROVIDERS:
        raise ValueError(
            f"Unknown provider: {provider}"
        )

    if limit < 1:
        raise ValueError(
            "Limit must be greater than zero"
        )

    model = PROVIDERS[provider]()

    dataset_path = (
        BASE_DIR / "datasets/raw/pilot_questions.json"
    )

    questions = load_dataset(dataset_path)

    results = []

    for question in questions[:limit]:

        print(
            f"Testing {provider} | {question['id']}"
        )

        user_prompt = build_prompt(
            question["question"]
        )

        record = {

            "question_id": question["id"],

            "category": question["category"],

            "question": question["question"],

            "expected_answer": question["expected_answer"],

            "timestamp": datetime.now(
                timezone.utc
            ).isoformat()
        }

        try:

            response = model.generate(
                SYSTEM_PROMPT,
                user_prompt
            )

            record.update(
                asdict(response)
            )

            record["status"] = (
                "success"
                if response.answer
                else "empty"
            )

        except requests.exceptions.HTTPError as error:

            response = error.response

            status_code = (
                response.status_code
                if response is not None
                else None
            )

            # Do not expose API keys or sensitive headers.
            error_message = (
                response.text[:500]
                if response is not None
                else str(error)
            )

            record.update({
                "provider": provider,
                "model": model.model,
                "answer": None,
                "latency": None,
                "input_tokens": None,
                "output_tokens": None,
                "status": "error",
                "http_status": status_code,
                "error": "HTTPError"
            })

            print("\n========== API ERROR ==========")
            print(f"Provider: {provider}")
            print(f"Model: {model.model}")
            print(f"HTTP Status: {status_code}")
            print(f"Message: {error_message}")
            print("================================\n")

        except requests.exceptions.RequestException as error:

            record.update({
                "provider": provider,
                "model": model.model,
                "answer": None,
                "latency": None,
                "input_tokens": None,
                "output_tokens": None,
                "status": "error",
                "error": type(error).__name__
            })

            print(f"Network error: {type(error).__name__}")

        results.append(record)

    RESULTS_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = (
        f"{provider}_"
        f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')}.json"
    )

    output_path = RESULTS_PATH / filename

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(
        f"\nResults saved to: {output_path}"
    )

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="LLM Reasoning Benchmark"
    )

    parser.add_argument(
        "--provider",
        choices=list(PROVIDERS.keys()),
        required=True
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=1
    )

    args = parser.parse_args()

    run_benchmark(
        provider=args.provider,
        limit=args.limit
    )
