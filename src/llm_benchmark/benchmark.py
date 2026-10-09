"""Run a reproducible LLM reasoning benchmark with resumable execution."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import requests

from llm_benchmark.config import BASE_DIR, RESULTS_PATH, GEMINI_MODEL, QWEN_MODEL, GPT_OSS_MODEL, GPT_OSS_20B_MODEL
from llm_benchmark.prompts import SYSTEM_PROMPT, build_prompt
from llm_benchmark.models.gemini_model import GeminiModel
from llm_benchmark.models.groq_model import GroqModel
from llm_benchmark.evaluation.evaluator import normalize_answer, is_correct
from llm_benchmark.evaluation.metrics import calculate_metrics, calculate_metrics_by_category

PROVIDERS = {
    "gemini": lambda: GeminiModel(model=GEMINI_MODEL),
    "qwen": lambda: GroqModel(model=QWEN_MODEL),
    "gpt-oss": lambda: GroqModel(model=GPT_OSS_MODEL),
    "gpt-oss-20b": lambda: GroqModel(model=GPT_OSS_20B_MODEL),
}
GEMINI_429_STOP_THRESHOLD = 2

DATASETS = {
    "pilot": "datasets/raw/pilot_questions.json",
    "final": "datasets/raw/final_questions.json",
}


def load_dataset(path: Path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def get_checkpoint_path(provider: str, dataset: str = "pilot") -> Path:
    # Preserve existing pilot checkpoints, especially Gemini's 20 completed answers.
    filename = f"{provider}_checkpoint.json" if dataset == "pilot" else f"{provider}_{dataset}_checkpoint.json"
    return RESULTS_PATH / "checkpoints" / filename


def save_checkpoint(checkpoint_path: Path, provider: str, model_name: str,
                    limit: int, delay: float, results: list[dict],
                    dataset: str = "pilot", concurrency: int = 1):
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "provider": provider, "model": model_name, "dataset": dataset,
        "limit": limit, "delay_seconds": delay, "concurrency": concurrency,
        "updated_at": datetime.now(timezone.utc).isoformat(), "results": results,
    }
    temporary = checkpoint_path.with_suffix(".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=4, ensure_ascii=False)
    temporary.replace(checkpoint_path)


def load_checkpoint(checkpoint_path: Path) -> dict:
    with open(checkpoint_path, encoding="utf-8") as file:
        return json.load(file)


def remove_checkpoint(checkpoint_path: Path):
    if checkpoint_path.exists():
        checkpoint_path.unlink()


def get_completed_question_ids(results: list[dict]) -> set[str]:
    return {r["question_id"] for r in results if r.get("status") == "success" and r.get("question_id")}


def evaluate_question(provider: str, model, question: dict) -> dict:
    record = {
        "question_id": question["id"], "category": question["category"],
        "question": question["question"], "expected_answer": question["expected_answer"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if "difficulty" in question:
        record["difficulty"] = question["difficulty"]
    try:
        response = model.generate(
            SYSTEM_PROMPT, build_prompt(question["question"]))
        record.update(asdict(response))
        record["status"] = "success" if response.answer and response.answer.strip(
        ) else "empty"
        record["normalized_answer"] = normalize_answer(response.answer)
        record["normalized_expected"] = normalize_answer(
            question["expected_answer"])
        record["correct"] = is_correct(
            response.answer, question["expected_answer"])
    except requests.exceptions.HTTPError as error:
        http_response = error.response
        record.update({
            "provider": provider, "model": model.model, "answer": None,
            "latency": None, "input_tokens": None, "output_tokens": None,
            "status": "error", "normalized_answer": "",
            "normalized_expected": normalize_answer(question["expected_answer"]),
            "correct": False, "http_status": http_response.status_code if http_response is not None else None,
            "error": "HTTPError", "error_message": http_response.text[:500] if http_response is not None else str(error),
        })
    except requests.exceptions.RequestException as error:
        record.update({
            "provider": provider, "model": model.model, "answer": None,
            "latency": None, "input_tokens": None, "output_tokens": None,
            "status": "error", "normalized_answer": "",
            "normalized_expected": normalize_answer(question["expected_answer"]),
            "correct": False, "error": type(error).__name__,
            "error_message": str(error)[:500],
        })
    return record


def is_rate_limited(record: dict) -> bool:
    """Recognize HTTP 429, including errors without an HTTP response object."""
    if record.get("status") != "error":
        return False
    if record.get("http_status") == 429:
        return True
    message = str(record.get("error_message") or "").lower()
    return "429" in message or "resource_exhausted" in message


def run_benchmark(provider: str, limit: int = 1, delay: float = 0.0,
                  resume: bool = False, dataset: str = "pilot", concurrency: int = 1):
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider: {provider}")
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    if limit < 1 or delay < 0 or concurrency < 1:
        raise ValueError(
            "Limit and concurrency must be positive; delay cannot be negative")

    questions = load_dataset(BASE_DIR / DATASETS[dataset])
    if limit > len(questions):
        raise ValueError(
            f"Dataset {dataset} contains only {len(questions)} questions")
    selected = questions[:limit]
    selected_ids = {q["id"] for q in selected}
    model = PROVIDERS[provider]()

    if dataset == "pilot":
        checkpoint_path = get_checkpoint_path(provider)
    else:
        checkpoint_path = get_checkpoint_path(provider, dataset)
    results = []

    if resume and checkpoint_path.exists():
        checkpoint = load_checkpoint(checkpoint_path)
        if checkpoint.get("model") != model.model:
            raise ValueError(
                "Checkpoint model does not match the current model")
        if checkpoint.get("dataset", "pilot") != dataset:
            raise ValueError(
                "Checkpoint dataset does not match the selected dataset")
        # An older checkpoint may contain a smaller limit; keep only selected IDs.
        results = [r for r in checkpoint.get(
            "results", []) if r.get("question_id") in selected_ids]
        print(f"Resuming {provider}/{dataset}: {len(results)} saved records")
    elif not resume:
        remove_checkpoint(checkpoint_path)

    completed = get_completed_question_ids(results)
    results = [r for r in results if r.get("status") == "success"]
    remaining = [q for q in selected if q["id"] not in completed]
    print(
        f"Provider: {provider} | Dataset: {dataset} | Remaining: {len(remaining)} | Workers: {concurrency}")

    def store(record):
        results.append(record)
        save_checkpoint(checkpoint_path, provider, model.model,
                        limit, delay, results, dataset, concurrency)
        print(
            f"{record['question_id']}: {record['status']} | checkpoint saved")

    quota_stop = False
    if concurrency == 1:
        consecutive_429 = 0
        for index, question in enumerate(remaining):
            record = evaluate_question(provider, model, question)
            store(record)
            if provider == "gemini" and is_rate_limited(record):
                consecutive_429 += 1
                if consecutive_429 >= GEMINI_429_STOP_THRESHOLD:
                    quota_stop = True
                    print(
                        f"Gemini: {consecutive_429} consecutive HTTP 429 errors. "
                        "Stopping early to protect quota and preserve checkpoint."
                    )
                    break
            else:
                consecutive_429 = 0
            if delay and index < len(remaining) - 1:
                time.sleep(delay)
    else:
        # Each worker owns its own model client; checkpoint writes happen only on the main thread.
        def worker(question):
            worker_model = PROVIDERS[provider]()
            return evaluate_question(provider, worker_model, question)

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = []
            for index, question in enumerate(remaining):
                futures.append(executor.submit(worker, question))
                if delay and index < len(remaining) - 1:
                    time.sleep(delay)
            for future in as_completed(futures):
                store(future.result())

    # Parallel jobs may already be running when a 429 arrives, so the
    # early-stop quota guard applies only to sequential Gemini runs.
    # Stable dataset ordering even when workers finish out of order.
    by_id = {r["question_id"]: r for r in results}
    results = [by_id[q["id"]] for q in selected if q["id"] in by_id]
    unfinished = [q["id"] for q in selected if q["id"]
                  not in get_completed_question_ids(results)]
    metrics = calculate_metrics(results)
    categories = calculate_metrics_by_category(results)
    summary = {
        "provider": provider, "model": model.model,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "benchmark_config": {"dataset": dataset, "limit": limit,
                             "delay_seconds": delay, "concurrency": concurrency},
        "completed": not unfinished, "unfinished_question_ids": unfinished,
        "stopped_due_to_rate_limit": quota_stop,
        **metrics, "by_category": categories,
    }
    print("\n========== BENCHMARK SUMMARY ==========")
    print(f"Model: {model.model} | Dataset: {dataset}")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print(f"Completed: {not unfinished} | Unfinished: {len(unfinished)}")
    if quota_stop:
        print(
            "Stopped early after repeated Gemini 429 responses; resume later with --resume.")

    RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    # Keep historical pilot naming; final files are clearly marked.
    prefix = provider if dataset == "pilot" else f"{provider}_{dataset}"
    details_path = RESULTS_PATH / f"{prefix}_{timestamp}.json"
    summary_path = RESULTS_PATH / f"{prefix}_summary_{timestamp}.json"
    for path, payload in ((details_path, results), (summary_path, summary)):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=4, ensure_ascii=False)
    if not unfinished:
        remove_checkpoint(checkpoint_path)
        print("Benchmark completed. Checkpoint removed.")
    else:
        print(
            f"Unfinished questions. Resume with --resume. Checkpoint: {checkpoint_path}")
    print(f"Detailed results: {details_path}\nSummary: {summary_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM Reasoning Benchmark")
    parser.add_argument("--provider", choices=list(PROVIDERS), required=True)
    parser.add_argument("--dataset", choices=list(DATASETS), default="pilot")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_benchmark(provider=args.provider, limit=args.limit, delay=args.delay,
                  resume=args.resume, dataset=args.dataset, concurrency=args.concurrency)
