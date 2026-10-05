import time
import requests

from llm_benchmark.config import GROQ_API_KEY

from llm_benchmark.models.base import (
    BaseLLM,
    LLMResponse,
)


class GroqModel(BaseLLM):
    """
    Generic client for models hosted on Groq.
    """

    def __init__(self, model: str):

        if not GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is missing"
            )

        self.model = model

        self.url = (
            "https://api.groq.com/openai/v1/"
            "chat/completions"
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMResponse:

        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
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
            "max_completion_tokens": 512,
        }

        max_attempts = 3

        for attempt in range(1, max_attempts + 1):

            start = time.perf_counter()

            response = requests.post(
                self.url,
                headers=headers,
                json=payload,
                timeout=90,
            )

            latency = time.perf_counter() - start

            # Temporary API problems:
            # 429 = rate limit
            # 500 = internal server error
            # 502 = bad gateway
            # 503 = service unavailable / over capacity
            retryable_status_codes = {
                429,
                500,
                502,
                503,
            }

            if (
                response.status_code
                in retryable_status_codes
                and attempt < max_attempts
            ):

                wait_time = 2 ** attempt

                print(
                    f"Groq temporary error "
                    f"({response.status_code}). "
                    f"Retry {attempt}/{max_attempts - 1} "
                    f"in {wait_time}s..."
                )

                time.sleep(wait_time)

                continue

            # Raise HTTPError if the final attempt
            # still failed.
            response.raise_for_status()

            data = response.json()

            answer = (
                data["choices"][0]["message"]
                .get("content")
                or ""
            )

            usage = data.get(
                "usage",
                {}
            )

            return LLMResponse(
                provider="groq",
                model=self.model,
                answer=answer.strip(),
                latency=round(latency, 3),
                input_tokens=usage.get(
                    "prompt_tokens"
                ),
                output_tokens=usage.get(
                    "completion_tokens"
                ),
            )

        raise RuntimeError(
            "Groq request failed after all retries."
        )
