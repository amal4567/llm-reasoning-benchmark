import time
import requests

from llm_benchmark.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
)

from llm_benchmark.models.base import (
    BaseLLM,
    LLMResponse,
)


class GeminiModel(BaseLLM):
    """
    Google Gemini model wrapper.

    Includes retry handling for temporary API errors
    such as rate limits and server-side failures.
    """

    RETRYABLE_STATUS_CODES = {
        429,
        500,
        502,
        503,
        504,
    }

    MAX_ATTEMPTS = 4

    def __init__(
        self,
        model: str = GEMINI_MODEL,
    ):
        if not GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY is missing"
            )

        self.model = model

        self.url = (
            "https://generativelanguage.googleapis.com/"
            f"v1beta/models/{model}:generateContent"
        )

    @staticmethod
    def _get_retry_delay(
        response: requests.Response,
        attempt: int,
    ) -> float:
        """
        Determine how long to wait before retrying.

        Priority:
        1. Retry-After header returned by the API.
        2. Exponential backoff.
        """

        retry_after = response.headers.get(
            "Retry-After"
        )

        if retry_after:
            try:
                return max(
                    float(retry_after),
                    0.0,
                )
            except ValueError:
                pass

        # Exponential backoff:
        # attempt 1 -> 2 seconds
        # attempt 2 -> 4 seconds
        # attempt 3 -> 8 seconds

        return float(
            2 ** attempt
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMResponse:
        """
        Send a prompt to Gemini and return
        a standardized LLMResponse.
        """

        headers = {
            "x-goog-api-key": GEMINI_API_KEY,
            "Content-Type": "application/json",
        }

        payload = {
            "system_instruction": {
                "parts": [
                    {
                        "text": system_prompt
                    }
                ]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": user_prompt
                        }
                    ],
                }
            ],
            "generationConfig": {
                "maxOutputTokens": 512
            },
        }

        # Measure the complete model call,
        # including retries and waiting time.
        total_start = time.perf_counter()

        for attempt in range(
            1,
            self.MAX_ATTEMPTS + 1,
        ):
            response = requests.post(
                self.url,
                headers=headers,
                json=payload,
                timeout=90,
            )

            # =================================================
            # SUCCESS
            # =================================================

            if response.ok:
                total_latency = (
                    time.perf_counter()
                    - total_start
                )

                data = response.json()

                candidates = data.get(
                    "candidates",
                    [],
                )

                answer = ""

                if candidates:
                    parts = (
                        candidates[0]
                        .get("content", {})
                        .get("parts", [])
                    )

                    answer = "\n".join(
                        part.get(
                            "text",
                            "",
                        )
                        for part in parts
                        if "text" in part
                    ).strip()

                usage = data.get(
                    "usageMetadata",
                    {},
                )

                input_tokens = usage.get(
                    "promptTokenCount"
                )

                output_tokens = usage.get(
                    "candidatesTokenCount"
                )

                return LLMResponse(
                    provider="google",
                    model=self.model,
                    answer=answer,
                    latency=round(
                        total_latency,
                        3,
                    ),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )

            # =================================================
            # RETRYABLE ERROR
            # =================================================

            should_retry = (
                response.status_code
                in self.RETRYABLE_STATUS_CODES
                and attempt < self.MAX_ATTEMPTS
            )

            if should_retry:
                wait_time = (
                    self._get_retry_delay(
                        response,
                        attempt,
                    )
                )

                print(
                    f"Gemini temporary error "
                    f"({response.status_code}). "
                    f"Attempt "
                    f"{attempt}/"
                    f"{self.MAX_ATTEMPTS}. "
                    f"Retrying in "
                    f"{wait_time} seconds..."
                )

                time.sleep(
                    wait_time
                )

                continue

            # =================================================
            # FINAL / NON-RETRYABLE ERROR
            # =================================================

            response.raise_for_status()

        raise RuntimeError(
            "Gemini request failed "
            "after all retry attempts."
        )
