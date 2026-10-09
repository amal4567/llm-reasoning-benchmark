# Pilot Benchmark Analysis

## 1. Objective

The purpose of the pilot benchmark was to validate the experimental
pipeline before running the final large-scale benchmark.

The pilot was designed to verify:

- dataset loading and validation;
- prompt construction;
- communication with the model APIs;
- automatic answer evaluation;
- latency and token collection;
- checkpoint and resume mechanisms;
- robustness to temporary API failures;
- generation of reproducible benchmark results.

The pilot dataset contains 30 questions distributed equally across
three reasoning categories:

- Mathematics: 10 questions
- Logic: 10 questions
- Commonsense: 10 questions

All models were evaluated using the same zero-shot protocol and the
same system prompt.

---

## 2. Models

The benchmark currently considers three language models:

| Provider | Model            |
| -------- | ---------------- |
| Groq     | Qwen 3.8 27B     |
| Groq     | GPT-OSS 120B     |
| Google   | Gemini 3.8 Flash |

---

## 3. Pilot Results

### Qwen 3.8 27B

Qwen successfully completed all 30 pilot questions.

| Metric                      |  Result |
| --------------------------- | ------: |
| Successful requests         | 30 / 30 |
| Failed requests             |       0 |
| Correct answers             |      30 |
| Accuracy                    |    100% |
| API success rate            |    100% |
| Overall completion accuracy |    100% |
| Average latency             | 1.394 s |
| Average input tokens        |    92.2 |
| Average output tokens       |     2.5 |

Accuracy by category:

| Category    | Accuracy |
| ----------- | -------: |
| Mathematics |     100% |
| Logic       |     100% |
| Commonsense |     100% |

---

### GPT-OSS 120B

GPT-OSS successfully completed all 30 pilot questions.

| Metric                      |  Result |
| --------------------------- | ------: |
| Successful requests         | 30 / 30 |
| Failed requests             |       0 |
| Correct answers             |      30 |
| Accuracy                    |    100% |
| API success rate            |    100% |
| Overall completion accuracy |    100% |
| Average latency             | 4.127 s |
| Average input tokens        |   141.5 |
| Average output tokens       |   44.37 |

Accuracy by category:

| Category    | Accuracy |
| ----------- | -------: |
| Mathematics |     100% |
| Logic       |     100% |
| Commonsense |     100% |

---

### Gemini 3.8 Flash

The Gemini pilot could not yet be completed because the API repeatedly
returned temporary service errors and network timeouts.

Observed failures included:

- HTTP 503 temporary service errors;
- request read timeouts.

The benchmark retry and checkpoint mechanisms behaved as expected.

Because Gemini did not successfully return an answer during the current
pilot attempts, no conclusion about its reasoning accuracy can be drawn
from these failures.

The observed API success rate for the attempted smoke test was 0%, but
this represents API availability rather than reasoning performance.

The Gemini experiment will therefore be retried when the service becomes
available.

---

## 4. Preliminary Comparison

Both Qwen 3.8 27B and GPT-OSS 120B achieved perfect reasoning accuracy
on the pilot dataset.

However, their execution characteristics were different.

| Metric                | Qwen 3.8 27B | GPT-OSS 120B |
| --------------------- | -----------: | -----------: |
| Accuracy              |         100% |         100% |
| API success rate      |         100% |         100% |
| Average latency       |      1.394 s |      4.127 s |
| Average input tokens  |         92.2 |        141.5 |
| Average output tokens |          2.5 |        44.37 |

Qwen was approximately 2.96 times faster than GPT-OSS on average during
the pilot.

GPT-OSS also produced substantially more output tokens despite receiving
the same instruction to return only the final answer.

These observations concern efficiency and response behavior and should
not be interpreted as evidence that one model has better reasoning
ability, since both models obtained identical accuracy on the pilot.

---

## 5. Main Finding of the Pilot

The most important result of the pilot is that the current questions are
not sufficiently difficult to discriminate between the reasoning
capabilities of the evaluated models.

Both successfully evaluated models obtained 100% accuracy across all
three categories.

This suggests a ceiling effect: the benchmark is currently too easy for
meaningful comparison based on reasoning accuracy.

The final benchmark must therefore contain more challenging questions.

---

## 6. Final Dataset Strategy

The final benchmark will contain 150 questions:

| Category    | Questions |
| ----------- | --------: |
| Mathematics |        50 |
| Logic       |        50 |
| Commonsense |        50 |
| Total       |       150 |

Each category should contain questions with different levels of
difficulty.

A target distribution is:

| Difficulty | Questions per category | Total |
| ---------- | ---------------------: | ----: |
| Easy       |                     10 |    30 |
| Medium     |                     20 |    60 |
| Hard       |                     20 |    60 |
| Total      |                     50 |   150 |

The easy questions preserve basic reasoning coverage.

The medium and hard questions are intended to reduce the ceiling effect
observed during the pilot and provide greater discrimination between
models.

---

## 7. Evaluation Principles

The final benchmark will preserve the experimental principles validated
during the pilot:

- identical questions for all models;
- identical system prompt;
- zero-shot evaluation;
- deterministic reference answers;
- automatic answer normalization and comparison;
- separate measurement of reasoning accuracy and API reliability;
- latency measurement;
- token usage measurement;
- checkpointing and resumable execution;
- identical evaluation code for all models.

API failures will not automatically be counted as reasoning failures.

Reasoning accuracy will be calculated using successful model responses,
while API success rate and overall completion accuracy will be reported
separately.

---

## 8. Pilot Conclusion

The pilot successfully validated the benchmark infrastructure and
evaluation pipeline.

Qwen 3.8 27B and GPT-OSS 120B successfully completed all pilot
questions, while the Gemini experiment exposed the importance of the
implemented retry and checkpoint mechanisms.

The perfect accuracy obtained by the successfully evaluated models also
revealed that the pilot dataset is too easy for the final comparative
study.

The next stage is therefore to construct a larger and more challenging
150-question dataset while preserving the same controlled experimental
protocol.
