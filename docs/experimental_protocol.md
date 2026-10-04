# Experimental Protocol

## Project

Comparative Evaluation of Large Language Models on Reasoning Tasks.

## 1. Objective

Evaluate and compare the reasoning capabilities of three language models using a standardized benchmark.

## 2. Selected Models

- GPT-5.4 Mini (OpenAI)
- Gemini 3.8 Flash (Google)
- Llama 3.3 70B (via Groq)

Exact model versions and availability will be verified before experimentation.

## 3. Dataset

- Pilot: 30 questions.
- Target: 150 questions.
- Categories: Mathematics, Logic, Commonsense.
- Language: English.
- Questions with objective reference answers.

## 4. Evaluation Method

Zero-shot prompting will be used.

All models will receive the same task instructions and questions.

External tools and web search will be disabled.

Generation parameters will be recorded, including temperature, output-token limit and reasoning settings where supported.

## 5. Evaluation Metrics

**Accuracy:** Percentage of correctly answered questions.

**Latency:** Response time measured in seconds.

**Token usage:** Number of input and output tokens reported by each provider, when available.

API failures and missing answers will be recorded separately from incorrect answers.

## 6. Reproducibility

Each experiment will record:

- Model name and version.
- Dataset version.
- Prompt version.
- Execution date.
- Model configuration.
- Raw response.
- Extracted final answer.
- Evaluation result.

## 7. Limitations

The benchmark will provide a comparison on a limited set of reasoning tasks. Results should not be interpreted as a universal ranking of language models.
