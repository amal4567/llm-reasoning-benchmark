
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMResponse:

    provider: str
    model: str
    answer: str
    latency: float

    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None


class BaseLLM(ABC):

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> LLMResponse:

        pass
