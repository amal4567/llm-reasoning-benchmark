from statistics import mean
from typing import Any


def calculate_metrics(
    results: list[dict[str, Any]]
) -> dict[str, Any]:
    """
    Calculate global benchmark metrics.

    Metrics:
    - accuracy:
      reasoning accuracy calculated only on successful
      API responses.

    - api_success_rate:
      percentage of API requests that successfully
      returned a model answer.

    - overall_completion_accuracy:
      percentage of correct answers over all attempted
      benchmark questions, including API failures.
    """

    # ========================================================
    # EMPTY RESULTS
    # ========================================================

    if not results:
        return {
            "total_questions": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "correct_answers": 0,
            "incorrect_answers": 0,
            "accuracy": 0.0,
            "api_success_rate": 0.0,
            "overall_completion_accuracy": 0.0,
            "average_latency": None,
            "average_input_tokens": None,
            "average_output_tokens": None,
        }

    # ========================================================
    # BASIC COUNTS
    # ========================================================

    total_questions = len(results)

    successful = [
        result
        for result in results
        if result.get("status") == "success"
    ]

    failed = [
        result
        for result in results
        if result.get("status") != "success"
    ]

    # ========================================================
    # CORRECT / INCORRECT ANSWERS
    # ========================================================

    correct_answers = sum(
        1
        for result in successful
        if result.get("correct") is True
    )

    incorrect_answers = sum(
        1
        for result in successful
        if result.get("correct") is False
    )

    # ========================================================
    # REASONING ACCURACY
    # ========================================================

    if successful:
        accuracy = (
            correct_answers
            / len(successful)
            * 100
        )
    else:
        accuracy = 0.0

    # ========================================================
    # API SUCCESS RATE
    # ========================================================

    api_success_rate = (
        len(successful)
        / total_questions
        * 100
    )

    # ========================================================
    # OVERALL COMPLETION ACCURACY
    # ========================================================

    overall_completion_accuracy = (
        correct_answers
        / total_questions
        * 100
    )

    # ========================================================
    # LATENCY
    # ========================================================

    latencies = [
        result["latency"]
        for result in successful
        if result.get("latency") is not None
    ]

    # ========================================================
    # INPUT TOKENS
    # ========================================================

    input_tokens = [
        result["input_tokens"]
        for result in successful
        if result.get("input_tokens") is not None
    ]

    # ========================================================
    # OUTPUT TOKENS
    # ========================================================

    output_tokens = [
        result["output_tokens"]
        for result in successful
        if result.get("output_tokens") is not None
    ]

    # ========================================================
    # FINAL METRICS
    # ========================================================

    return {
        "total_questions": total_questions,

        "successful_requests": len(successful),

        "failed_requests": len(failed),

        "correct_answers": correct_answers,

        "incorrect_answers": incorrect_answers,

        "accuracy": round(
            accuracy,
            2
        ),

        "api_success_rate": round(
            api_success_rate,
            2
        ),

        "overall_completion_accuracy": round(
            overall_completion_accuracy,
            2
        ),

        "average_latency": (
            round(
                mean(latencies),
                3
            )
            if latencies
            else None
        ),

        "average_input_tokens": (
            round(
                mean(input_tokens),
                2
            )
            if input_tokens
            else None
        ),

        "average_output_tokens": (
            round(
                mean(output_tokens),
                2
            )
            if output_tokens
            else None
        ),
    }


# ============================================================
# METRICS BY CATEGORY
# ============================================================

def calculate_metrics_by_category(
    results: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """
    Group benchmark results by category and calculate
    the same metrics for each category.

    Example categories:
    - mathematics
    - logic
    - commonsense
    """

    categories: dict[
        str,
        list[dict[str, Any]]
    ] = {}

    # --------------------------------------------------------
    # Group results by category
    # --------------------------------------------------------

    for result in results:

        category = result.get(
            "category"
        )

        if not category:
            continue

        if category not in categories:
            categories[category] = []

        categories[category].append(
            result
        )

    # --------------------------------------------------------
    # Calculate metrics for each category
    # --------------------------------------------------------

    metrics_by_category = {}

    for category, category_results in categories.items():

        metrics_by_category[category] = (
            calculate_metrics(
                category_results
            )
        )

    return metrics_by_category
