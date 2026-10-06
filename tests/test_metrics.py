from llm_benchmark.evaluation.metrics import (
    calculate_metrics,
    calculate_metrics_by_category,
)


# ============================================================
# GLOBAL METRICS
# ============================================================

def test_calculate_metrics():

    results = [
        {
            "status": "success",
            "correct": True,
            "latency": 2.0,
            "input_tokens": 100,
            "output_tokens": 10,
        },
        {
            "status": "success",
            "correct": False,
            "latency": 4.0,
            "input_tokens": 120,
            "output_tokens": 20,
        },
    ]

    metrics = calculate_metrics(
        results
    )

    assert metrics["total_questions"] == 2

    assert metrics["successful_requests"] == 2

    assert metrics["failed_requests"] == 0

    assert metrics["correct_answers"] == 1

    assert metrics["incorrect_answers"] == 1

    assert metrics["accuracy"] == 50.0

    assert (
        metrics["api_success_rate"]
        == 100.0
    )

    assert (
        metrics["overall_completion_accuracy"]
        == 50.0
    )

    assert (
        metrics["average_latency"]
        == 3.0
    )

    assert (
        metrics["average_input_tokens"]
        == 110.0
    )

    assert (
        metrics["average_output_tokens"]
        == 15.0
    )


# ============================================================
# API FAILURE
# ============================================================

def test_metrics_with_api_failure():

    results = [
        {
            "status": "success",
            "correct": True,
            "latency": 2.0,
            "input_tokens": 100,
            "output_tokens": 10,
        },
        {
            "status": "error",
            "correct": False,
            "latency": None,
            "input_tokens": None,
            "output_tokens": None,
        },
    ]

    metrics = calculate_metrics(
        results
    )

    assert metrics["total_questions"] == 2

    assert metrics["successful_requests"] == 1

    assert metrics["failed_requests"] == 1

    # Reasoning accuracy:
    # 1 correct / 1 successful response
    assert metrics["accuracy"] == 100.0

    # API success rate:
    # 1 successful / 2 attempted
    assert (
        metrics["api_success_rate"]
        == 50.0
    )

    # End-to-end:
    # 1 correct / 2 attempted
    assert (
        metrics["overall_completion_accuracy"]
        == 50.0
    )


# ============================================================
# EMPTY RESULTS
# ============================================================

def test_empty_results():

    metrics = calculate_metrics([])

    assert metrics["total_questions"] == 0

    assert metrics["successful_requests"] == 0

    assert metrics["failed_requests"] == 0

    assert metrics["correct_answers"] == 0

    assert metrics["incorrect_answers"] == 0

    assert metrics["accuracy"] == 0.0

    assert (
        metrics["api_success_rate"]
        == 0.0
    )

    assert (
        metrics["overall_completion_accuracy"]
        == 0.0
    )

    assert (
        metrics["average_latency"]
        is None
    )

    assert (
        metrics["average_input_tokens"]
        is None
    )

    assert (
        metrics["average_output_tokens"]
        is None
    )


# ============================================================
# METRICS BY CATEGORY
# ============================================================

def test_metrics_by_category():

    results = [
        # ----------------------------------------------------
        # Mathematics
        # 2 successful
        # 1 correct
        # Accuracy = 50%
        # ----------------------------------------------------
        {
            "category": "mathematics",
            "status": "success",
            "correct": True,
            "latency": 2.0,
            "input_tokens": 100,
            "output_tokens": 10,
        },
        {
            "category": "mathematics",
            "status": "success",
            "correct": False,
            "latency": 4.0,
            "input_tokens": 120,
            "output_tokens": 20,
        },

        # ----------------------------------------------------
        # Logic
        # 1 successful and correct
        # 1 API error
        #
        # Reasoning accuracy = 100%
        # API success rate = 50%
        # ----------------------------------------------------
        {
            "category": "logic",
            "status": "success",
            "correct": True,
            "latency": 3.0,
            "input_tokens": 90,
            "output_tokens": 5,
        },
        {
            "category": "logic",
            "status": "error",
            "correct": False,
            "latency": None,
            "input_tokens": None,
            "output_tokens": None,
        },

        # ----------------------------------------------------
        # Commonsense
        # 1 successful and correct
        # ----------------------------------------------------
        {
            "category": "commonsense",
            "status": "success",
            "correct": True,
            "latency": 1.0,
            "input_tokens": 80,
            "output_tokens": 4,
        },
    ]

    metrics = calculate_metrics_by_category(
        results
    )

    # --------------------------------------------------------
    # Categories exist
    # --------------------------------------------------------

    assert set(metrics.keys()) == {
        "mathematics",
        "logic",
        "commonsense",
    }

    # ========================================================
    # MATHEMATICS
    # ========================================================

    mathematics = metrics[
        "mathematics"
    ]

    assert mathematics["total_questions"] == 2

    assert mathematics["successful_requests"] == 2

    assert mathematics["correct_answers"] == 1

    assert mathematics["incorrect_answers"] == 1

    assert mathematics["accuracy"] == 50.0

    assert mathematics["api_success_rate"] == 100.0

    assert (
        mathematics["overall_completion_accuracy"]
        == 50.0
    )

    assert mathematics["average_latency"] == 3.0

    # ========================================================
    # LOGIC
    # ========================================================

    logic = metrics[
        "logic"
    ]

    assert logic["total_questions"] == 2

    assert logic["successful_requests"] == 1

    assert logic["failed_requests"] == 1

    assert logic["correct_answers"] == 1

    assert logic["incorrect_answers"] == 0

    assert logic["accuracy"] == 100.0

    assert logic["api_success_rate"] == 50.0

    assert (
        logic["overall_completion_accuracy"]
        == 50.0
    )

    assert logic["average_latency"] == 3.0

    # ========================================================
    # COMMONSENSE
    # ========================================================

    commonsense = metrics[
        "commonsense"
    ]

    assert commonsense["total_questions"] == 1

    assert commonsense["successful_requests"] == 1

    assert commonsense["correct_answers"] == 1

    assert commonsense["accuracy"] == 100.0

    assert commonsense["api_success_rate"] == 100.0

    assert (
        commonsense["overall_completion_accuracy"]
        == 100.0
    )

    assert commonsense["average_latency"] == 1.0


# ============================================================
# EMPTY CATEGORY METRICS
# ============================================================

def test_empty_metrics_by_category():

    metrics = calculate_metrics_by_category(
        []
    )

    assert metrics == {}
