import time
import requests

from llm_benchmark.config import (
    GROQ_API_KEY,
)

from llm_benchmark.models.base import (
    BaseLLM,
    LLMResponse,
)


class GroqModel(BaseLLM):
    """
    Groq model wrapper.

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
        model: str,
    ):
        if not GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is missing"
            )

        self.model = model

        self.url = (
            "https://api.groq.com/"
            "openai/v1/chat/completions"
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

        return float(
            2 ** attempt
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMResponse:
        """
        Send a prompt through Groq and return
        a standardized LLMResponse.
        """

        headers = {
            "Authorization": (
                f"Bearer {GROQ_API_KEY}"
            ),
            "Content-Type": (
                "application/json"
            ),
        }

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],

            "max_completion_tokens": 2048 if self.model == "openai/gpt-oss-20b" else 512,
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

                answer = (
                    data["choices"][0]
                    ["message"]
                    .get("content")
                    or ""
                )

                usage = data.get(
                    "usage",
                    {},
                )

                # Diagnose empty content without changing benchmark settings.
                # GPT-OSS reasoning tokens may exhaust the completion budget.
                if not answer.strip():
                    choice = data["choices"][0]
                    details = usage.get("completion_tokens_details") or {}
                    print(
                        "Groq empty response diagnostic: "
                        f"model={self.model}, "
                        f"finish_reason={choice.get('finish_reason')}, "
                        f"completion_tokens={usage.get('completion_tokens')}, "
                        f"reasoning_tokens={details.get('reasoning_tokens')}, "
                        f"max_completion_tokens={payload['max_completion_tokens']}"
                    )

                return LLMResponse(
                    provider="groq",
                    model=self.model,
                    answer=answer.strip(),
                    latency=round(
                        total_latency,
                        3,
                    ),
                    input_tokens=usage.get(
                        "prompt_tokens"
                    ),
                    output_tokens=usage.get(
                        "completion_tokens"
                    ),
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
                    f"Groq temporary error "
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
            "Groq request failed "
            "after all retry attempts."
        )
