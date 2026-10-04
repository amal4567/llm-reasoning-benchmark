from pathlib import Path

from llm_benchmark.config import (
    BASE_DIR,
    DATASET_PATH,
    RESULTS_PATH,
    APP_ENV,
)


def test_project_root():
    assert BASE_DIR.exists()
    assert (BASE_DIR / "pyproject.toml").is_file()


def test_paths():
    assert isinstance(DATASET_PATH, Path)
    assert isinstance(RESULTS_PATH, Path)
    assert DATASET_PATH.is_absolute()
    assert RESULTS_PATH.is_absolute()


def test_environment():
    assert APP_ENV in [
        "development",
        "testing",
        "production"
    ]
