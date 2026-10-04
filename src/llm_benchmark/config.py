
from pathlib import Path
from dotenv import load_dotenv
import os

# Project root
BASE_DIR = Path(__file__).resolve().parents[2]

# Load environment variables
load_dotenv(BASE_DIR / ".env")

# Project configuration
APP_ENV = os.getenv("APP_ENV", "development")

DATASET_PATH = BASE_DIR / os.getenv(
    "DATASET_PATH",
    "datasets/processed/"
)

RESULTS_PATH = BASE_DIR / os.getenv(
    "RESULTS_PATH",
    "results/"
)

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
