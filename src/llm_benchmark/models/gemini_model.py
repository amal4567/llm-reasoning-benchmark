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
    Client for the Google Gemini API.
    """

    def __init__(self, model=GEMINI_MODEL):

        if not GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY is missing"
            )

        self.model = model

        self.url = (
            "https://generativelanguage.googleapis.com/"
            f"v1beta/models/{model}:generateContent"
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMResponse:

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

        # Maximum number of API attempts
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

            # ----------------------------------
            # Handle temporary Gemini overload
            # ----------------------------------

            if (
                response.status_code == 503
                and attempt < max_attempts
            ):

                wait_time = 2 ** attempt

                print(
                    f"Gemini unavailable (503). "
                    f"Retry {attempt}/{max_attempts - 1} "
                    f"in {wait_time}s..."
                )

                time.sleep(wait_time)

                continue

            # Raise an exception for:
            # 400, 401, 403, 404, 429, 500, 503...
            response.raise_for_status()

            # ----------------------------------
            # Parse API response
            # ----------------------------------

            data = response.json()

            candidates = data.get(
                "candidates",
                []
            )

            answer = ""

            if candidates:

                parts = (
                    candidates[0]
                    .get("content", {})
                    .get("parts", [])
                )

                answer = "\n".join(
                    part.get("text", "")
                    for part in parts
                    if "text" in part
                ).strip()

            # ----------------------------------
            # Token usage
            # ----------------------------------

            usage = data.get(
                "usageMetadata",
                {}
            )

            input_tokens = usage.get(
                "promptTokenCount"
            )

            output_tokens = usage.get(
                "candidatesTokenCount"
            )

            # ----------------------------------
            # Standardized benchmark response
            # ----------------------------------

            return LLMResponse(
                provider="google",
                model=self.model,
                answer=answer,
                latency=round(latency, 3),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

        # Normally unreachable because
        # response.raise_for_status() handles
        # the last failed attempt.
        raise RuntimeError(
            "Gemini request failed after all retries."
        )
