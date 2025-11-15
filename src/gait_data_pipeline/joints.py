# src/gait_data_pipeline/joints.py
from __future__ import annotations

import os
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import pandas as pd

from .paths import patients_dir, data_dir


def jointdata_etl(
    valid_patients: Iterable[str],
    patients_root: str | Path | None = None,
    output_csv: str | Path | None = None,
) -> Path:
    """
    Extract joint movement data for valid patients and write a combined CSV.

    Each test session for a patient is kept separate by appending a unique
    session number to the patient identifier, e.g. `12345_(1)`, `12345_(2)`.

    This is a refactored version of the original `jointdata_etl(valid_patients)`
    function from the notebook, adapted to work as part of a reusable package.

    Parameters
    ----------
    valid_patients : Iterable[str]
        Iterable of valid patient identifiers. Only data for these patients
        will be included in the output.
    patients_root : str or Path or None, optional
        Root directory containing the `patients/` folder. If None, the
        package-level `patients_dir()` helper is used.
    output_csv : str or Path or None, optional
        Path to the output CSV file. If None, defaults to
        `data_dir() / "combined_joint_data.csv"`.

    Returns
    -------
    Path
        Path to the written CSV file.

    Raises
    ------
    RuntimeError
        If no valid joint data is found (nothing was written).
    """
    # Normalise valid patient IDs to strings
    valid_patients = set(str(v) for v in valid_patients)

    # Determine root directory for patients
    root = Path(patients_root) if patients_root is not None else patients_dir()

    # Track how many sessions we have seen per patient
    session_counts: dict[str, int] = defaultdict(int)

    # Store per-session DataFrames
    all_sessions_data: list[pd.DataFrame] = []

    for subdir, _dirnames, files in os.walk(root):
        for file in files:
            if not file.endswith("jointdata.json"):
                continue

            filename = Path(subdir) / file
            path_parts = filename.parts

            # Extract patient ID and session date from the directory structure
            # .../patients/<patient>/sessions/<date>/.../jointdata.json
            try:
                patients_idx = path_parts.index("patients")
                sessions_idx = path_parts.index("sessions")
                patient = str(path_parts[patients_idx + 1])
                session_date = str(path_parts[sessions_idx + 1])
            except (ValueError, IndexError):
                # Skip if the expected directory layout is not present
                continue

            # Only process valid patients
            if patient not in valid_patients:
                continue

            # Assign a unique session identifier for this patient
            session_counts[patient] += 1
            unique_patient_id = f"{patient}_({session_counts[patient]})"

            # Read JSON file
            try:
                with filename.open("r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, json.JSONDecodeError):
                # Skip unreadable or malformed JSON files
                continue

            # Extract per-frame data within each step
            session_data: list[list[object]] = []
            for step in data.get("Steps", []):
                for frame in step.get("Frames", []):
                    try:
                        ts = frame["Timestamp"]
                        jp = frame["Joint_Positions"]
                        jr = frame["Joint_Rotations"]
                    except KeyError:
                        # Skip frames missing required fields
                        continue

                    session_data.append(
                        [unique_patient_id, session_date, ts, jp, jr]
                    )

            # Convert this session's data into a DataFrame (if not empty)
            if session_data:
                session_df = pd.DataFrame(
                    session_data,
                    columns=[
                        "ID",
                        "Date",
                        "Timestamp",
                        "JointPosition",
                        "JointRotation",
                    ],
                )
                all_sessions_data.append(session_df)

    # Combine and write output
    if not all_sessions_data:
        raise RuntimeError("No valid joint data found; nothing was written.")

    final_df = pd.concat(all_sessions_data, ignore_index=True)

    if output_csv is None:
        output_csv = data_dir() / "combined_joint_data.csv"
    else:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)

    final_df.to_csv(output_csv, index=False)
    return output_csv
