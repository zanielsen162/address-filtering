"""Repository-relative locations shared by the CLI and notebooks."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
EXAMPLE_DATA_DIR = PROJECT_ROOT / "data" / "examples"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
