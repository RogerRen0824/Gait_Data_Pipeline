# src/gait_data_pipeline/patients.py
from __future__ import annotations

import os
import csv
from fnmatch import fnmatch
from pathlib import Path
from typing import Iterable, Set

import pandas as pd

from .paths import patients_dir, data_dir


def load_valid_patient_ids(file_path: str | Path) -> Set[str]:
    """
    Load the set of valid patient identifiers from a hospital-wide *_patients.csv file.

    Parameters
    ----------
    file_path : str or Path
        Path to the hospital patients CSV file. The file is expected to contain
        a column named 'identifier'.

    Returns
    -------
    Set[str]
        A set of patient identifiers (as strings).
    """
    file_path = Path(file_path)
    df = pd.read_csv(file_path)
    # Cast to string to avoid issues like 001 vs 1.
    return set(df["identifier"].astype(str))


def build_patient_dataframe(
    valid_patients: Iterable[str],
    patients_root: str | Path | None = None,
) -> pd.DataFrame:
    """
    Traverse the patients/ directory, collect *_patient.csv files,
    and build a unified patient table filtered by valid_patients.

    This function mirrors the core logic of the original `patient_etl`
    in the notebook, but returns a DataFrame instead of writing to disk.

    Parameters
    ----------
    valid_patients : Iterable[str]
        An iterable of valid patient identifiers. Only rows whose identifier
        is in this set will be included.
    patients_root : str or Path or None, optional
        Root directory containing the per-patient subfolders.
        If None, `patients_dir()` is used.

    Returns
    -------
    pandas.DataFrame
        Combined patient information table.
    """
    valid_patients = set(str(v) for v in valid_patients)
    root = Path(patients_root) if patients_root is not None else patients_dir()

    pattern = "*_patient.csv"
    rows: list[list[str]] = []

    # Traverse patients directory tree and collect rows from *_patient.csv files.
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if not fnmatch(name, pattern):
                continue

            csv_path = Path(dirpath) / name
            with csv_path.open("r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                csv_rows = list(reader)

            # Same assumption as in the notebook: second row contains the patient data.
            if len(csv_rows) > 1:
                identifier = str(csv_rows[1][0])
                if identifier in valid_patients:
                    rows.append(csv_rows[1])

    headers = [
        "identifier",
        "databasePatientID",
        "clinicProvidedIdentifier",
        "forename",
        "surname",
        "dateOfBirth",
        "weight",
        "height",
        "sex",
        "email",
        "notes",
        "icds_a",
        "icds_b",
        "miscs",
        "dateModified",
        "dateCreated",
    ]

    df = pd.DataFrame(rows, columns=headers)
    return df


def run_patient_etl(
    hospital_patients_csv: str | Path,
    patients_root: str | Path | None = None,
    output_path: str | Path | None = None,
) -> Path:
    """
    High-level entry point for the patient ETL pipeline.

    This corresponds to the final lines in the original notebook, e.g.:

        valid_patients = load_valid_patient_ids('patients/..._patients.csv')
        patient_etl(valid_patients)

    Here we:
    1) Load valid patient IDs from the hospital-wide patients CSV.
    2) Build a combined patient DataFrame from per-patient *_patient.csv files.
    3) Write the result to a gzipped parquet file.

    Parameters
    ----------
    hospital_patients_csv : str or Path
        Path to the hospital-wide patients CSV file with an 'identifier' column.
    patients_root : str or Path or None, optional
        Root folder containing per-patient subdirectories. If None, `patients_dir()`
        is used.
    output_path : str or Path or None, optional
        Output path for the parquet file. If None, defaults to
        `data_dir() / "df.parquet.gzip"`.

    Returns
    -------
    Path
        The path to the written parquet file.
    """
    hospital_patients_csv = Path(hospital_patients_csv)
    valid_ids = load_valid_patient_ids(hospital_patients_csv)

    df = build_patient_dataframe(valid_ids, patients_root=patients_root)

    if output_path is None:
        output_path = data_dir() / "df.parquet.gzip"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(output_path, compression="gzip")
    return output_path
