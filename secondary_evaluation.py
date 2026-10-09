
import json
from pathlib import Path

from llm_benchmark.evaluation.evaluator import (
    is_correct,
    is_correct_with_units,
)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

FILES = {
    "Qwen 27B": "qwen_final_20261008_222144_452062.json",
    "GPT-OSS 20B": "gpt-oss-20b_final_20261009_165658_126826.json",
    "GPT-OSS 120B": "gpt-oss_final_20261008_225613_762736.json",
}


def main():
    print("\n=== ÉVALUATION SECONDAIRE ===\n")

    for model_name, filename in FILES.items():
        path = RESULTS_DIR / filename

        with path.open("r", encoding="utf-8") as file:
            records = json.load(file)

        successful = [
            record
            for record in records
            if record.get("status") == "success"
        ]

        original_correct = sum(
            record.get("correct") is True
            for record in successful
        )

        secondary_correct = sum(
            is_correct_with_units(
                record.get("answer"),
                record.get("expected_answer"),
            )
            for record in successful
        )

        total = len(successful)

        if total == 0:
            print(f"{model_name}: aucune réponse valide")
            continue

        original_accuracy = original_correct / total * 100
        secondary_accuracy = secondary_correct / total * 100

        print(f"Modèle: {model_name}")
        print(f"  Réponses évaluées: {total}")
        print(
            f"  Accuracy originale: "
            f"{original_accuracy:.2f}%"
        )
        print(
            f"  Accuracy secondaire: "
            f"{secondary_accuracy:.2f}%"
        )
        print(
            f"  Réponses récupérées: "
            f"{secondary_correct - original_correct}"
        )
        print()


if __name__ == "__main__":
    main()
