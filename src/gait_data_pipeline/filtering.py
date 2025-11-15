# src/gait_data_pipeline/filtering.py
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Set, Tuple

import pandas as pd

from .paths import data_dir


def load_patient_ids_from_zones(zone_file: str | Path) -> Set[str]:
    """
    Load unique patient IDs from the patients_zone_timestamps CSV file.

    This corresponds to the logic:

        patient_speed_zone_file = "patients_zone_timestamps.csv"
        patient_data = pd.read_csv(patient_speed_zone_file)
        patient_ids = set(patient_data['Patient_ID'].astype(str))

    Parameters
    ----------
    zone_file : str or Path
        Path to the `patients_zone_timestamps.csv` file.

    Returns
    -------
    set of str
        Set of patient IDs (as strings).
    """
    zone_file = Path(zone_file)
    df = pd.read_csv(zone_file)
    return set(df["Patient_ID"].astype(str))


def filter_joint_data_by_ids(
    joint_file: str | Path,
    valid_ids: Iterable[str],
    output_file: str | Path | None = None,
) -> Path:
    """
    Filter the combined joint data to keep only rows whose ID is in valid_ids.

    This corresponds to the core of `get_filtered_joint_data.ipynb`:

        total_joint_data_file = "combined_joint_data.csv"
        total_joint_data = pd.read_csv(total_joint_data_file)
        filtered_joint_data = total_joint_data[
            total_joint_data['ID'].astype(str).isin(patient_ids)
        ]
        filtered_joint_data.to_csv("filtered_joint_data.csv", index=False)

    Parameters
    ----------
    joint_file : str or Path
        Path to the full joint data CSV (e.g. `combined_joint_data.csv`).
    valid_ids : iterable of str
        Patient IDs to keep.
    output_file : str or Path or None, optional
        Where to write the filtered CSV. If None, defaults to
        `data_dir() / "filtered_joint_data.csv"`.

    Returns
    -------
    Path
        Path to the written filtered CSV.
    """
    joint_file = Path(joint_file)
    valid_ids = set(str(v) for v in valid_ids)

    df = pd.read_csv(joint_file)
    filtered = df[df["ID"].astype(str).isin(valid_ids)]

    if output_file is None:
        output_file = data_dir() / "filtered_joint_data.csv"
    else:
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)

    filtered.to_csv(output_file, index=False)
    return output_file


def check_filtered_ids(
    zone_file: str | Path,
    filtered_joint_file: str | Path,
) -> Tuple[Set[str], Set[str]]:
    """
    Compare patient IDs between the zone file and the filtered joint data.

    This refactors the second cell of `get_filtered_joint_data.ipynb` into
    a reusable function.

    Parameters
    ----------
    zone_file : str or Path
        Path to `patients_zone_timestamps.csv`.
    filtered_joint_file : str or Path
        Path to `filtered_joint_data.csv`.

    Returns
    -------
    missing_in_filtered : set of str
        IDs that exist in the zone file but not in the filtered joint data.
    extra_in_filtered : set of str
        IDs that exist in the filtered joint data but not in the zone file.
    """
    zone_file = Path(zone_file)
    filtered_joint_file = Path(filtered_joint_file)

    # IDs from zone file
    speeds_zone_df = pd.read_csv(zone_file)
    speeds_zone_ids = set(speeds_zone_df.iloc[:, 0].astype(str).unique())

    # IDs from filtered joint data
    filtered_joint_df = pd.read_csv(filtered_joint_file)
    filtered_joint_ids = set(filtered_joint_df.iloc[:, 0].astype(str).unique())

    missing_in_filtered = speeds_zone_ids - filtered_joint_ids
    extra_in_filtered = filtered_joint_ids - speeds_zone_ids

    return missing_in_filtered, extra_in_filtered


def run_filtering_pipeline(
    zone_file: str | Path = "patients_zone_timestamps.csv",
    joint_file: str | Path | None = None,
    output_file: str | Path | None = None,
    check: bool = True,
) -> Path:
    """
    High-level helper to run the joint data filtering pipeline in one call.

    1) Load patient IDs from the zone file.
    2) Filter the full joint data CSV by these IDs.
    3) Optionally check that IDs match between zone file and filtered joint data.

    Parameters
    ----------
    zone_file : str or Path, default "patients_zone_timestamps.csv"
        Path to the patients_zone_timestamps file.
    joint_file : str or Path or None, optional
        Path to the full joint data CSV. If None, defaults to
        `data_dir() / "combined_joint_data.csv"`.
    output_file : str or Path or None, optional
        Path to filtered joint CSV. If None, defaults to
        `data_dir() / "filtered_joint_data.csv"`.
    check : bool, default True
        Whether to perform an ID consistency check after filtering.

    Returns
    -------
    Path
        Path to the filtered joint data CSV.
    """
    zone_file = Path(zone_file)

    if joint_file is None:
        joint_file = data_dir() / "combined_joint_data.csv"
    else:
        joint_file = Path(joint_file)

    # 1. Load valid IDs
    valid_ids = load_patient_ids_from_zones(zone_file)

    # 2. Filter joint data
    filtered_path = filter_joint_data_by_ids(
        joint_file=joint_file,
        valid_ids=valid_ids,
        output_file=output_file,
    )

    # 3. Optional consistency check
    if check:
        missing, extra = check_filtered_ids(zone_file, filtered_path)
        if missing:
            print("WARNING - IDs present in zone file but missing in filtered joint data:", missing)
        if extra:
            print("WARNING - IDs present in filtered joint data but not in zone file:", extra)
        if not missing and not extra:
            print("ID sets match between zone file and filtered joint data.")

    return filtered_path
