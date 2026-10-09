import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BASE_DIR / ".env")


APP_ENV = os.getenv(
    "APP_ENV",
    "development"
)

DATASET_PATH = BASE_DIR / os.getenv(
    "DATASET_PATH",
    "datasets/processed/"
)

RESULTS_PATH = BASE_DIR / os.getenv(
    "RESULTS_PATH",
    "results/"
)


# API Keys
GEMINI_API_KEY = os.getenv(
    "GEMINI_API_KEY"
)

GROQ_API_KEY = os.getenv(
    "GROQ_API_KEY"
)


# Models
GEMINI_MODEL = "gemini-3.8-flash"

QWEN_MODEL = "qwen/qwen3.8-27b"

GPT_OSS_MODEL = "openai/gpt-oss-120b"

GPT_OSS_20B_MODEL = "openai/gpt-oss-20b"
