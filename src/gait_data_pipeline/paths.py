# src/gait_data_pipeline/paths.py
from __future__ import annotations
import os
from pathlib import Path

def get_project_root() -> Path:
    """
    Return to the project root directory:
    Default: Search upwards from the current working directory until a directory marked 'patients' or 'src' is found.
    You can adjust this according to your project structure.
    """
    cwd = Path.cwd()
    # Simplified version: Assuming you run it directly in the project root directory
    return cwd

def patients_dir(root: Path | None = None) -> Path:
    root = root or get_project_root()
    return root / "patients"

def data_dir(root: Path | None = None) -> Path:
    root = root or get_project_root()
    d = root / "Data"
    d.mkdir(parents=True, exist_ok=True)
    return d

def output_dir(root: Path | None = None) -> Path:
    root = root or get_project_root()
    d = root / "output"
    d.mkdir(parents=True, exist_ok=True)
    return d
