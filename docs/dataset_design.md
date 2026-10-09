# Final Benchmark Dataset Design

## 1. Objective

The final dataset aims to evaluate and compare language models
on reasoning tasks of varying difficulty.

The dataset contains 150 questions across three categories:

- Mathematics
- Logic
- Commonsense

Each category contains 50 questions.

## 2. Difficulty Distribution

| Difficulty | Per Category | Total |
| ---------- | -----------: | ----: |
| Easy       |           10 |    30 |
| Medium     |           20 |    60 |
| Hard       |           20 |    60 |
| Total      |           50 |   150 |

Difficulty labels represent the intended complexity of a question,
not an empirically validated measure of difficulty.

## 3. Question Format

Each question follows this JSON structure:

{
"id": "M001",
"category": "mathematics",
"difficulty": "easy",
"question": "What is 15 + 27?",
"expected_answer": "42"
}

All fields are mandatory.

## 4. Question Identifiers

Each question must have a unique identifier.

- M001–M050: Mathematics
- L001–L050: Logic
- C001–C050: Commonsense

Identifiers must remain stable across experiments.

## 5. Mathematics

Easy questions involve basic arithmetic and direct calculations.

Medium questions involve multiple reasoning steps, algebra,
percentages, ratios, or applied quantitative problems.

Hard questions involve more complex multi-step reasoning,
constraints, combinatorics, or mathematical deductions.

All questions must have unambiguous, verifiable answers.

## 6. Logic

Easy questions involve direct deductions and simple ordering.

Medium questions involve several logical conditions,
conditional reasoning, or multiple constraints.

Hard questions involve multi-step deduction, constraint
satisfaction, or complex logical relationships.

Questions must have exactly one defensible expected answer.

## 7. Commonsense

Easy questions involve basic everyday knowledge.

Medium questions involve causal reasoning, planning,
physical reasoning, or practical situations.

Hard questions involve multi-step practical reasoning,
interacting constraints, or counterfactual situations.

Questions must avoid subjective judgments and ambiguous
answers.

## 8. Answer Format

Questions must explicitly request a short final answer.

Expected answers must be compatible with automatic
normalization and exact-match evaluation.

Where possible, answers should be:

- integers;
- single words;
- Yes/No;
- clearly specified short labels.

Questions requiring long explanations or multiple valid
phrasings should be avoided.

## 9. Quality Requirements

Every question must satisfy these requirements:

- written in English;
- unique identifier;
- unique question text;
- correct category;
- valid difficulty;
- nonempty expected answer;
- unambiguous interpretation;
- independently verified reference answer;
- no dependence on current events or external APIs;
- no duplicate or near-duplicate reasoning problems.

## 10. Experimental Consistency

All models must receive the same 150 questions.

The same zero-shot prompt and evaluation procedure
must be used across all models.

The dataset must be frozen before final model evaluation.

Questions must not be changed after observing final
model results.

## 11. Limitations

Difficulty classification is initially based on the
complexity of the reasoning required.

The dataset is a curated benchmark rather than a
representative sample of all reasoning tasks.

Exact-match evaluation may reject semantically correct
answers with unexpected formatting.

These limitations must be documented when interpreting
the final results.
