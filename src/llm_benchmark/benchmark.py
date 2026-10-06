import json
import argparse
import time
import requests

from pathlib import Path
from dataclasses import asdict
from datetime import datetime, timezone

from llm_benchmark.config import (
    BASE_DIR,
    RESULTS_PATH,
    GEMINI_MODEL,
    QWEN_MODEL,
    GPT_OSS_MODEL,
)

from llm_benchmark.prompts import (
    SYSTEM_PROMPT,
    build_prompt,
)

from llm_benchmark.models.gemini_model import GeminiModel
from llm_benchmark.models.groq_model import GroqModel

from llm_benchmark.evaluation.evaluator import (
    normalize_answer,
    is_correct,
)

from llm_benchmark.evaluation.metrics import (
    calculate_metrics,
    calculate_metrics_by_category,
)


# ============================================================
# AVAILABLE PROVIDERS
# ============================================================

PROVIDERS = {
    "gemini": lambda: GeminiModel(model=GEMINI_MODEL),
    "qwen": lambda: GroqModel(model=QWEN_MODEL),
    "gpt-oss": lambda: GroqModel(model=GPT_OSS_MODEL),
}


# ============================================================
# DATASET
# ============================================================

def load_dataset(path: Path):
    """
    Load benchmark questions from a JSON file.
    """

    with open(
        path,
        encoding="utf-8",
    ) as file:
        return json.load(file)


# ============================================================
# CHECKPOINT HELPERS
# ============================================================

def get_checkpoint_path(
    provider: str,
) -> Path:
    """
    Return the checkpoint file path for a provider.
    """

    checkpoint_directory = (
        RESULTS_PATH
        / "checkpoints"
    )

    return (
        checkpoint_directory
        / f"{provider}_checkpoint.json"
    )


def save_checkpoint(
    checkpoint_path: Path,
    provider: str,
    model_name: str,
    limit: int,
    delay: float,
    results: list[dict],
):
    """
    Save the current benchmark progress.

    The checkpoint is updated after every question,
    which protects the benchmark against crashes
    or manual interruption.
    """

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_data = {
        "provider": provider,
        "model": model_name,
        "limit": limit,
        "delay_seconds": delay,
        "updated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "results": results,
    }

    temporary_path = (
        checkpoint_path.with_suffix(
            ".tmp"
        )
    )

    # Write first to a temporary file.
    # This reduces the risk of corrupting the
    # checkpoint if the program stops while saving.

    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            checkpoint_data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # Replace the old checkpoint only after
    # the temporary file has been written.

    temporary_path.replace(
        checkpoint_path
    )


def load_checkpoint(
    checkpoint_path: Path,
) -> dict:
    """
    Load an existing checkpoint.
    """

    with open(
        checkpoint_path,
        encoding="utf-8",
    ) as file:
        return json.load(file)


def remove_checkpoint(
    checkpoint_path: Path,
):
    """
    Remove a checkpoint after a successful
    benchmark completion.
    """

    if checkpoint_path.exists():
        checkpoint_path.unlink()


def get_completed_question_ids(
    results: list[dict],
) -> set[str]:
    """
    Return question IDs that have already received
    a usable model response.

    Only successful responses are considered
    completed.

    API errors and empty responses are intentionally
    excluded so that --resume can retry them.
    """

    return {
        result["question_id"]
        for result in results
        if (
            result.get("status") == "success"
            and result.get("question_id")
        )
    }


# ============================================================
# BENCHMARK
# ============================================================

def run_benchmark(
    provider: str,
    limit: int = 1,
    delay: float = 0.0,
    resume: bool = False,
):
    """
    Run the benchmark for one provider.

    Features:
    - configurable number of questions
    - configurable delay between requests
    - automatic checkpoint after each question
    - resume support after interruption
    - global metrics
    - metrics by reasoning category
    - detailed JSON results
    - summary JSON
    """

    # ========================================================
    # VALIDATION
    # ========================================================

    if provider not in PROVIDERS:
        raise ValueError(
            f"Unknown provider: {provider}"
        )

    if limit < 1:
        raise ValueError(
            "Limit must be greater than zero"
        )

    if delay < 0:
        raise ValueError(
            "Delay cannot be negative"
        )

    # ========================================================
    # MODEL
    # ========================================================

    model = PROVIDERS[provider]()

    # ========================================================
    # DATASET
    # ========================================================

    dataset_path = (
        BASE_DIR
        / "datasets/raw/pilot_questions.json"
    )

    questions = load_dataset(
        dataset_path
    )

    selected_questions = (
        questions[:limit]
    )

    # ========================================================
    # CHECKPOINT
    # ========================================================

    checkpoint_path = (
        get_checkpoint_path(
            provider
        )
    )

    results = []

    if resume:
        if checkpoint_path.exists():
            checkpoint = load_checkpoint(
                checkpoint_path
            )

            checkpoint_model = (
                checkpoint.get("model")
            )

            if (
                checkpoint_model
                != model.model
            ):
                raise ValueError(
                    "Checkpoint model does not "
                    "match the current model."
                )

            results = checkpoint.get(
                "results",
                [],
            )

            print(
                "\n========== RESUME =========="
            )

            print(
                f"Checkpoint: "
                f"{checkpoint_path}"
            )

            print(
                f"Saved records: "
                f"{len(results)}"
            )

            print(
                "============================\n"
            )

        else:
            print(
                "\nNo checkpoint found. "
                "Starting a new benchmark.\n"
            )

    else:
        # A normal run starts from scratch.
        # Remove an old checkpoint belonging
        # to this provider if one exists.

        remove_checkpoint(
            checkpoint_path
        )

    # ========================================================
    # COMPLETED QUESTIONS
    # ========================================================

    completed_question_ids = (
        get_completed_question_ids(
            results
        )
    )

    # Remove old failed attempts from the in-memory
    # results before retrying them.
    #
    # Otherwise a question that previously returned
    # 429 and later succeeds would appear twice in
    # the final results.

    results = [
        result
        for result in results
        if (
            result.get("status")
            == "success"
        )
    ]

    # ========================================================
    # QUESTIONS STILL TO PROCESS
    # ========================================================

    remaining_questions = [
        question
        for question in selected_questions
        if (
            question["id"]
            not in completed_question_ids
        )
    ]

    if resume:
        print(
            f"Completed questions: "
            f"{len(completed_question_ids)}"
        )

        print(
            f"Remaining questions: "
            f"{len(remaining_questions)}\n"
        )

    # ========================================================
    # BENCHMARK LOOP
    # ========================================================

    for index, question in enumerate(
        remaining_questions
    ):
        print(
            f"Testing {provider} | "
            f"{question['id']}"
        )

        user_prompt = build_prompt(
            question["question"]
        )

        record = {
            "question_id": question["id"],
            "category": question["category"],
            "question": question["question"],
            "expected_answer": question[
                "expected_answer"
            ],
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        # ====================================================
        # MODEL REQUEST
        # ====================================================

        try:
            response = model.generate(
                SYSTEM_PROMPT,
                user_prompt,
            )

            record.update(
                asdict(response)
            )

            record["status"] = (
                "success"
                if response.answer
                else "empty"
            )

            record["normalized_answer"] = (
                normalize_answer(
                    response.answer
                )
            )

            record["normalized_expected"] = (
                normalize_answer(
                    question[
                        "expected_answer"
                    ]
                )
            )

            record["correct"] = (
                is_correct(
                    response.answer,
                    question[
                        "expected_answer"
                    ],
                )
            )

        # ====================================================
        # HTTP ERROR
        # ====================================================

        except requests.exceptions.HTTPError as error:
            response = error.response

            status_code = (
                response.status_code
                if response is not None
                else None
            )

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
                "normalized_answer": "",
                "normalized_expected": (
                    normalize_answer(
                        question[
                            "expected_answer"
                        ]
                    )
                ),
                "correct": False,
                "http_status": status_code,
                "error": "HTTPError",
            })

            print(
                "\n========== API ERROR =========="
            )

            print(
                f"Provider: {provider}"
            )

            print(
                f"Model: {model.model}"
            )

            print(
                f"HTTP Status: {status_code}"
            )

            print(
                f"Message: {error_message}"
            )

            print(
                "================================\n"
            )

        # ====================================================
        # NETWORK ERROR
        # ====================================================

        except requests.exceptions.RequestException as error:
            record.update({
                "provider": provider,
                "model": model.model,
                "answer": None,
                "latency": None,
                "input_tokens": None,
                "output_tokens": None,
                "status": "error",
                "normalized_answer": "",
                "normalized_expected": (
                    normalize_answer(
                        question[
                            "expected_answer"
                        ]
                    )
                ),
                "correct": False,
                "error": type(error).__name__,
            })

            print(
                f"Network error: "
                f"{type(error).__name__}"
            )

        # ====================================================
        # STORE CURRENT RESULT
        # ====================================================

        results.append(
            record
        )

        # ====================================================
        # SAVE CHECKPOINT
        # ====================================================

        save_checkpoint(
            checkpoint_path=checkpoint_path,
            provider=provider,
            model_name=model.model,
            limit=limit,
            delay=delay,
            results=results,
        )

        print(
            f"Checkpoint saved: "
            f"{question['id']}"
        )

        # ====================================================
        # DELAY BETWEEN REQUESTS
        # ====================================================

        is_last_question = (
            index
            == len(remaining_questions) - 1
        )

        if (
            delay > 0
            and not is_last_question
        ):
            print(
                f"Waiting {delay} seconds "
                "before next request..."
            )

            time.sleep(
                delay
            )

    # ========================================================
    # CHECK FOR UNFINISHED QUESTIONS
    # ========================================================

    successful_question_ids = (
        get_completed_question_ids(
            results
        )
    )

    unfinished_questions = [
        question
        for question in selected_questions
        if (
            question["id"]
            not in successful_question_ids
        )
    ]

    # ========================================================
    # GLOBAL METRICS
    # ========================================================

    metrics = calculate_metrics(
        results
    )

    # ========================================================
    # METRICS BY CATEGORY
    # ========================================================

    metrics_by_category = (
        calculate_metrics_by_category(
            results
        )
    )

    # ========================================================
    # TERMINAL SUMMARY
    # ========================================================

    print(
        "\n========== BENCHMARK SUMMARY =========="
    )

    print(
        f"Model: {model.model}"
    )

    print(
        f"Questions: "
        f"{metrics['total_questions']}"
    )

    print(
        f"Successful: "
        f"{metrics['successful_requests']}"
    )

    print(
        f"Failed: "
        f"{metrics['failed_requests']}"
    )

    print(
        f"Correct: "
        f"{metrics['correct_answers']}"
    )

    print(
        f"Incorrect: "
        f"{metrics['incorrect_answers']}"
    )

    print(
        f"Reasoning accuracy: "
        f"{metrics['accuracy']}%"
    )

    print(
        f"API success rate: "
        f"{metrics['api_success_rate']}%"
    )

    print(
        "Overall completion accuracy: "
        f"{metrics[
            'overall_completion_accuracy'
        ]}%"
    )

    print(
        f"Average latency: "
        f"{metrics['average_latency']} s"
    )

    print(
        "Average input tokens: "
        f"{metrics[
            'average_input_tokens'
        ]}"
    )

    print(
        "Average output tokens: "
        f"{metrics[
            'average_output_tokens'
        ]}"
    )

    # ========================================================
    # CATEGORY SUMMARY
    # ========================================================

    print(
        "\n========== BY CATEGORY =========="
    )

    for (
        category,
        category_metrics,
    ) in metrics_by_category.items():
        print(
            f"\n{category.upper()}"
        )

        print(
            "  Questions: "
            f"{category_metrics[
                'total_questions'
            ]}"
        )

        print(
            "  Successful: "
            f"{category_metrics[
                'successful_requests'
            ]}"
        )

        print(
            "  Failed: "
            f"{category_metrics[
                'failed_requests'
            ]}"
        )

        print(
            "  Accuracy: "
            f"{category_metrics[
                'accuracy'
            ]}%"
        )

        print(
            "  API success rate: "
            f"{category_metrics[
                'api_success_rate'
            ]}%"
        )

        print(
            "  Overall completion accuracy: "
            f"{category_metrics[
                'overall_completion_accuracy'
            ]}%"
        )

    print(
        "\n=======================================\n"
    )

    # ========================================================
    # RESULTS DIRECTORY
    # ========================================================

    RESULTS_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_timestamp = datetime.now(
        timezone.utc
    ).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    # ========================================================
    # SAVE DETAILED RESULTS
    # ========================================================

    results_filename = (
        f"{provider}_"
        f"{run_timestamp}.json"
    )

    results_path = (
        RESULTS_PATH
        / results_filename
    )

    with open(
        results_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # ========================================================
    # BUILD SUMMARY
    # ========================================================

    summary = {
        "provider": provider,
        "model": model.model,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "benchmark_config": {
            "limit": limit,
            "delay_seconds": delay,
        },

        "completed": (
            len(unfinished_questions) == 0
        ),

        "unfinished_question_ids": [
            question["id"]
            for question in unfinished_questions
        ],

        **metrics,

        "by_category": (
            metrics_by_category
        ),
    }

    # ========================================================
    # SAVE SUMMARY
    # ========================================================

    summary_filename = (
        f"{provider}_summary_"
        f"{run_timestamp}.json"
    )

    summary_path = (
        RESULTS_PATH
        / summary_filename
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # ========================================================
    # CHECKPOINT CLEANUP
    # ========================================================

    if not unfinished_questions:
        remove_checkpoint(
            checkpoint_path
        )

        print(
            "Benchmark completed successfully."
        )

        print(
            "Checkpoint removed."
        )

    else:
        print(
            "Benchmark contains unfinished "
            "questions."
        )

        print(
            f"Checkpoint kept at: "
            f"{checkpoint_path}"
        )

        print(
            "Run again with --resume "
            "to retry them."
        )

    # ========================================================
    # OUTPUT PATHS
    # ========================================================

    print(
        "Detailed results saved to: "
        f"{results_path}"
    )

    print(
        "Summary saved to: "
        f"{summary_path}"
    )

    return results


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "LLM Reasoning Benchmark"
        )
    )

    parser.add_argument(
        "--provider",
        choices=list(
            PROVIDERS.keys()
        ),
        required=True,
        help="Model to benchmark",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help=(
            "Maximum number of questions "
            "to evaluate"
        ),
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help=(
            "Delay in seconds between "
            "API requests"
        ),
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume an interrupted benchmark "
            "from its checkpoint"
        ),
    )

    args = parser.parse_args()

    run_benchmark(
        provider=args.provider,
        limit=args.limit,
        delay=args.delay,
        resume=args.resume,
    )
