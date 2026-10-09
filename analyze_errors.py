
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

FILES = {
    "Qwen 27B": "qwen_final_20261008_222144_452062.json",
    "GPT-OSS 20B": "gpt-oss-20b_final_20261009_165658_126826.json",
    "GPT-OSS 120B": "gpt-oss_final_20261008_225613_762736.json",
}

OUTPUT_FILE = RESULTS_DIR / "error_analysis.csv"

FIELDNAMES = [
    "model",
    "question_id",
    "category",
    "difficulty",
    "question",
    "expected_answer",
    "model_answer",
    "normalized_expected",
    "normalized_answer",
]


def load_results(filename):
    path = RESULTS_DIR / filename

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(f"Format inattendu dans {path}: liste attendue.")

    return data


def main():
    errors = []

    for model_name, filename in FILES.items():
        records = load_results(filename)

        model_errors = [
            record
            for record in records
            if record.get("status") == "success"
            and record.get("correct") is False
        ]

        for record in model_errors:
            errors.append(
                {
                    "model": model_name,
                    "question_id": record.get("question_id", ""),
                    "category": record.get("category", ""),
                    "difficulty": record.get("difficulty", ""),
                    "question": record.get("question", ""),
                    "expected_answer": record.get("expected_answer", ""),
                    "model_answer": record.get("answer", ""),
                    "normalized_expected": record.get(
                        "normalized_expected", ""
                    ),
                    "normalized_answer": record.get(
                        "normalized_answer", ""
                    ),
                }
            )

        print(f"{model_name}: {len(model_errors)} erreurs")

        by_category = Counter(
            record.get("category", "unknown")
            for record in model_errors
        )

        for category, count in sorted(by_category.items()):
            print(f"  - {category}: {count}")

    with OUTPUT_FILE.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(errors)

    print(f"\nTotal: {len(errors)} erreurs")
    print(f"Fichier créé: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
