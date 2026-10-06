from unittest.mock import Mock

import requests

from llm_benchmark.models.gemini_model import (
    GeminiModel,
)

from llm_benchmark.models.groq_model import (
    GroqModel,
)


# ============================================================
# HELPERS
# ============================================================

def make_response(
    status_code: int,
    json_data=None,
    headers=None,
):
    """
    Create a fake requests.Response object.

    This allows retry behavior to be tested
    without calling a real API.
    """

    response = Mock(
        spec=requests.Response
    )

    response.status_code = status_code

    response.ok = (
        200 <= status_code < 400
    )

    response.headers = (
        headers or {}
    )

    response.json.return_value = (
        json_data or {}
    )

    response.text = (
        f"Fake HTTP {status_code}"
    )

    if response.ok:
        response.raise_for_status.return_value = None
    else:
        http_error = (
            requests.exceptions.HTTPError(
                f"HTTP {status_code}"
            )
        )

        http_error.response = response

        response.raise_for_status.side_effect = (
            http_error
        )

    return response


# ============================================================
# GEMINI
# ============================================================

def test_gemini_retries_after_429(
    monkeypatch,
):
    """
    Gemini should retry after a 429 error
    and return the second successful response.
    """

    error_response = make_response(
        429,
        headers={
            "Retry-After": "0"
        },
    )

    success_response = make_response(
        200,
        json_data={
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": "42"
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 20,
                "candidatesTokenCount": 2,
            },
        },
    )

    post_mock = Mock(
        side_effect=[
            error_response,
            success_response,
        ]
    )

    monkeypatch.setattr(
        "llm_benchmark.models."
        "gemini_model.requests.post",
        post_mock,
    )

    monkeypatch.setattr(
        "llm_benchmark.models."
        "gemini_model.time.sleep",
        Mock(),
    )

    model = GeminiModel()

    result = model.generate(
        "system",
        "question",
    )

    assert result.answer == "42"

    assert result.provider == "google"

    assert result.input_tokens == 20

    assert result.output_tokens == 2

    assert post_mock.call_count == 2


def test_gemini_retries_after_503(
    monkeypatch,
):
    """
    Gemini should retry after a temporary
    503 server error.
    """

    error_response = make_response(
        503,
        headers={
            "Retry-After": "0"
        },
    )

    success_response = make_response(
        200,
        json_data={
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": "Yes"
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 15,
                "candidatesTokenCount": 1,
            },
        },
    )

    post_mock = Mock(
        side_effect=[
            error_response,
            success_response,
        ]
    )

    monkeypatch.setattr(
        "llm_benchmark.models."
        "gemini_model.requests.post",
        post_mock,
    )

    monkeypatch.setattr(
        "llm_benchmark.models."
        "gemini_model.time.sleep",
        Mock(),
    )

    model = GeminiModel()

    result = model.generate(
        "system",
        "question",
    )

    assert result.answer == "Yes"

    assert post_mock.call_count == 2


def test_gemini_does_not_retry_404(
    monkeypatch,
):
    """
    A 404 is not temporary.
    Gemini should fail immediately
    without retrying.
    """

    error_response = make_response(
        404
    )

    post_mock = Mock(
        return_value=error_response
    )

    monkeypatch.setattr(
        "llm_benchmark.models."
        "gemini_model.requests.post",
        post_mock,
    )

    model = GeminiModel()

    try:
        model.generate(
            "system",
            "question",
        )

        assert False, (
            "HTTPError was expected"
        )

    except requests.exceptions.HTTPError:
        pass

    assert post_mock.call_count == 1


# ============================================================
# GROQ
# ============================================================

def test_groq_retries_after_429(
    monkeypatch,
):
    """
    Groq should retry after a 429 error
    and return the second successful response.
    """

    error_response = make_response(
        429,
        headers={
            "Retry-After": "0"
        },
    )

    success_response = make_response(
        200,
        json_data={
            "choices": [
                {
                    "message": {
                        "content": "42"
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 2,
            },
        },
    )

    post_mock = Mock(
        side_effect=[
            error_response,
            success_response,
        ]
    )

    monkeypatch.setattr(
        "llm_benchmark.models."
        "groq_model.requests.post",
        post_mock,
    )

    monkeypatch.setattr(
        "llm_benchmark.models."
        "groq_model.time.sleep",
        Mock(),
    )

    model = GroqModel(
        model="fake-groq-model"
    )

    result = model.generate(
        "system",
        "question",
    )

    assert result.answer == "42"

    assert result.provider == "groq"

    assert result.input_tokens == 20

    assert result.output_tokens == 2

    assert post_mock.call_count == 2


def test_groq_retries_after_503(
    monkeypatch,
):
    """
    Groq should retry after a temporary
    503 server error.
    """

    error_response = make_response(
        503,
        headers={
            "Retry-After": "0"
        },
    )

    success_response = make_response(
        200,
        json_data={
            "choices": [
                {
                    "message": {
                        "content": "Yes"
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 15,
                "completion_tokens": 1,
            },
        },
    )

    post_mock = Mock(
        side_effect=[
            error_response,
            success_response,
        ]
    )

    monkeypatch.setattr(
        "llm_benchmark.models."
        "groq_model.requests.post",
        post_mock,
    )

    monkeypatch.setattr(
        "llm_benchmark.models."
        "groq_model.time.sleep",
        Mock(),
    )

    model = GroqModel(
        model="fake-groq-model"
    )

    result = model.generate(
        "system",
        "question",
    )

    assert result.answer == "Yes"

    assert post_mock.call_count == 2


def test_groq_does_not_retry_404(
    monkeypatch,
):
    """
    A 404 should fail immediately
    without retrying.
    """

    error_response = make_response(
        404
    )

    post_mock = Mock(
        return_value=error_response
    )

    monkeypatch.setattr(
        "llm_benchmark.models."
        "groq_model.requests.post",
        post_mock,
    )

    model = GroqModel(
        model="fake-groq-model"
    )

    try:
        model.generate(
            "system",
            "question",
        )

        assert False, (
            "HTTPError was expected"
        )

    except requests.exceptions.HTTPError:
        pass

    assert post_mock.call_count == 1


# ============================================================
# RETRY-AFTER
# ============================================================

def test_gemini_respects_retry_after(
    monkeypatch,
):
    """
    Gemini should use the Retry-After header
    when the API provides one.
    """

    error_response = make_response(
        429,
        headers={
            "Retry-After": "7"
        },
    )

    success_response = make_response(
        200,
        json_data={
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": "42"
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {},
        },
    )

    post_mock = Mock(
        side_effect=[
            error_response,
            success_response,
        ]
    )

    sleep_mock = Mock()

    monkeypatch.setattr(
        "llm_benchmark.models."
        "gemini_model.requests.post",
        post_mock,
    )

    monkeypatch.setattr(
        "llm_benchmark.models."
        "gemini_model.time.sleep",
        sleep_mock,
    )

    model = GeminiModel()

    model.generate(
        "system",
        "question",
    )

    sleep_mock.assert_called_once_with(
        7.0
    )
