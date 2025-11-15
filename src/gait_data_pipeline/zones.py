# src/gait_data_pipeline/zones.py
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import ruptures as rpt

from .paths import data_dir


# A segment is represented as (start_time, end_time, mean_speed)
Segment = Tuple[float, float, float]


# ========= Low-level segmentation helpers =========

def segment_speed_series(
    times: Sequence[float],
    speeds: Sequence[float],
    n_bkps: int = 6,
    model: str = "l2",
) -> List[Segment]:
    """
    Segment a 1D speed time series using `ruptures` and return a list of segments.

    Parameters
    ----------
    times : sequence of float
        Time stamps in seconds, strictly increasing.
    speeds : sequence of float
        Speed values (e.g. m/s) at the corresponding times.
    n_bkps : int, default 6
        Number of change points (i.e. number of segments) to detect.
    model : {"l1", "l2", "rbf", ...}, default "l2"
        Model passed to `rpt.Binseg`.

    Returns
    -------
    list of (start_time, end_time, mean_speed)
        One entry per detected segment.
    """
    times_arr = np.asarray(times, dtype=float)
    speeds_arr = np.asarray(speeds, dtype=float)

    if len(times_arr) == 0 or len(speeds_arr) == 0:
        return []

    # Ensure time stamps are strictly increasing
    order = np.argsort(times_arr)
    times_arr = times_arr[order]
    speeds_arr = speeds_arr[order]

    algo = rpt.Binseg(model=model).fit(speeds_arr)
    # `predict` returns change-point indices (end indices of segments)
    bkps = algo.predict(n_bkps=n_bkps)

    segments: List[Segment] = []
    start_idx = 0
    for end_idx in bkps:
        seg_slice = slice(start_idx, end_idx)
        seg_times = times_arr[seg_slice]
        seg_speeds = speeds_arr[seg_slice]
        if len(seg_times) == 0:
            start_idx = end_idx
            continue

        start_time = float(seg_times[0])
        end_time = float(seg_times[-1])
        mean_speed = float(np.mean(seg_speeds))
        segments.append((start_time, end_time, mean_speed))
        start_idx = end_idx

    return segments


# ========= Patient-level helpers =========

def find_speed_file(
    patient_folder: str | Path,
    suffixes: Iterable[str] = (".xlsx", ".csv"),
    keyword: str = "speed",
) -> Path | None:
    """
    Locate a speed data file in a patient folder.

    Default heuristic: look for a file whose name contains `keyword`
    and ends with one of the given suffixes.

    Parameters
    ----------
    patient_folder : str or Path
        Directory for a single patient.
    suffixes : iterable of str, default (".xlsx", ".csv")
        Allowed file extensions.
    keyword : str, default "speed"
        Substring that must appear in the filename (case-insensitive).

    Returns
    -------
    Path or None
        Path to the speed file if found, otherwise None.
    """
    patient_folder = Path(patient_folder)

    for fname in os.listdir(patient_folder):
        lower = fname.lower()
        if keyword in lower and any(lower.endswith(sfx) for sfx in suffixes):
            return patient_folder / fname

    return None


def load_speed_data(speed_file: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load speed time series (time, speed) from a CSV or Excel file.

    The file is expected to contain at least:
    - a time column: one of ["Time", "Timestamp", "t"] (case-insensitive)
    - a speed column: one of ["Speed", "Speed (m/s)", "Segment_Speed (m/s)"]

    Parameters
    ----------
    speed_file : str or Path
        Path to the speed file.

    Returns
    -------
    times : np.ndarray
        Time stamps in seconds (or arbitrary time units).
    speeds : np.ndarray
        Speed values (e.g. m/s).
    """
    speed_file = Path(speed_file)
    if speed_file.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(speed_file)
    else:
        df = pd.read_csv(speed_file)

    df_cols = {c.strip().lower(): c for c in df.columns}

    # Candidate column names for time
    time_candidates = ["time", "timestamp", "t"]
    time_col = None
    for cand in time_candidates:
        if cand in df_cols:
            time_col = df_cols[cand]
            break

    # Candidate column names for speed
    speed_candidates = ["speed", "speed (m/s)", "segment_speed (m/s)"]
    speed_col = None
    for cand in speed_candidates:
        if cand in df_cols:
            speed_col = df_cols[cand]
            break

    if time_col is None or speed_col is None:
        raise ValueError(
            f"Could not find suitable time/speed columns in {speed_file}. "
            f"Available columns: {list(df.columns)}"
        )

    times = df[time_col].to_numpy(dtype=float)
    speeds = df[speed_col].to_numpy(dtype=float)
    return times, speeds


def segment_patient_speed_file(
    speed_file: str | Path,
    n_bkps: int = 6,
    model: str = "l2",
) -> pd.DataFrame:
    """
    Segment a single patient's speed file and return a DataFrame of segments.

    The resulting DataFrame has columns:
    ["Start_Time", "End_Time", "Segment_Speed (m/s)"].

    Parameters
    ----------
    speed_file : str or Path
        Path to the speed data file for one patient.
    n_bkps : int, default 6
        Number of breakpoints used by `ruptures`.
    model : str, default "l2"
        Model passed to `rpt.Binseg`.

    Returns
    -------
    pandas.DataFrame
        Segment table for this patient.
    """
    times, speeds = load_speed_data(speed_file)
    segments = segment_speed_series(times, speeds, n_bkps=n_bkps, model=model)

    if not segments:
        return pd.DataFrame(columns=["Start_Time", "End_Time", "Segment_Speed (m/s)"])

    df = pd.DataFrame(
        segments,
        columns=["Start_Time", "End_Time", "Segment_Speed (m/s)"],
    )
    return df


def run_segmentation_for_all_patients(
    root_folder: str | Path,
    n_bkps: int = 6,
    model: str = "l2",
    speed_keyword: str = "speed",
    segmented_suffix: str = "_segmented_speed_data.xlsx",
) -> None:
    """
    Run speed segmentation for all patients under a given root directory.

    For each patient subfolder:
    - try to find a speed file using `find_speed_file`
    - run segmentation
    - save `<patient_id><segmented_suffix>` in that patient folder

    Parameters
    ----------
    root_folder : str or Path
        Root folder that contains one subfolder per patient.
    n_bkps : int, default 6
        Number of breakpoints for `ruptures`.
    model : str, default "l2"
        Model passed to `rpt.Binseg`.
    speed_keyword : str, default "speed"
        Keyword used to locate the speed file in each patient folder.
    segmented_suffix : str, default "_segmented_speed_data.xlsx"
        Suffix for the output file name (patient_id + suffix).
    """
    root_folder = Path(root_folder)

    for patient_folder in os.listdir(root_folder):
        patient_path = root_folder / patient_folder
        if not patient_path.is_dir():
            continue

        speed_file = find_speed_file(patient_path, keyword=speed_keyword)
        if speed_file is None:
            print(f"[zones] No speed file found for patient {patient_folder}")
            continue

        try:
            seg_df = segment_patient_speed_file(speed_file, n_bkps=n_bkps, model=model)
            if seg_df.empty:
                print(f"[zones] No segments found for patient {patient_folder}")
                continue

            out_path = patient_path / f"{patient_folder}{segmented_suffix}"
            seg_df.to_excel(out_path, index=False)
            print(f"[zones] Segmented speed data saved for {patient_folder}: {out_path}")
        except Exception as exc:
            print(f"[zones] Error processing {speed_file}: {exc}")


# ========= Building zone timestamp table =========

ZONE_ORDER = [
    "Low_BF",
    "Mid_BF",
    "High_BF",
    "High_NoBF",
    "Mid_NoBF",
    "Low_NoBF",
]


def build_zone_timestamps_for_patient(
    segmented_file: str | Path,
    zone_order: Sequence[str] = ZONE_ORDER,
) -> List[float]:
    """
    Build a flat list of [Start_zone, End_zone, ...] timestamps
    for a single patient from `<patient_id>_segmented_speed_data.xlsx`.

    Default policy:
    - sort segments by Start_Time ascending
    - take the first len(zone_order) segments
    - map them in order to zone_order

    If there are fewer segments than zones, the remaining zones are filled with NaN.

    Parameters
    ----------
    segmented_file : str or Path
        Path to the segmented speed data file for one patient.
    zone_order : sequence of str, default ZONE_ORDER
        The zone names in order.

    Returns
    -------
    list of float
        Flattened list: [Start_zone1, End_zone1, Start_zone2, End_zone2, ...].
    """
    segmented_file = Path(segmented_file)
    df = pd.read_excel(segmented_file)

    if df.empty:
        return [float("nan")] * (2 * len(zone_order))

    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    df = df.sort_values("Start_Time")

    df = df.head(len(zone_order))

    starts = df["Start_Time"].to_list()
    ends = df["End_Time"].to_list()

    if len(starts) < len(zone_order):
        pad_len = len(zone_order) - len(starts)
        starts.extend([float("nan")] * pad_len)
        ends.extend([float("nan")] * pad_len)

    flat_values: List[float] = []
    for s, e in zip(starts, ends):
        flat_values.extend([float(s), float(e)])

    return flat_values


def build_zone_timestamp_table(
    root_folder: str | Path,
    zone_order: Sequence[str] = ZONE_ORDER,
    segmented_suffix: str = "_segmented_speed_data.xlsx",
    output_csv: str | Path | None = None,
) -> Path:
    """
    Build `patients_zone_timestamps.csv` from per-patient segmented speed files.

    For each patient folder under `root_folder`, this function expects a file
    named `<patient_id><segmented_suffix>` to be present. It then constructs
    a table with columns:

    - Patient_ID
    - Start_<zone>, End_<zone>  for each zone in zone_order

    Parameters
    ----------
    root_folder : str or Path
        Root folder containing one subfolder per patient.
    zone_order : sequence of str, default ZONE_ORDER
        The zone names and their order.
    segmented_suffix : str, default "_segmented_speed_data.xlsx"
        Suffix used for each patient's segmented speed file.
    output_csv : str or Path or None, optional
        If provided, write the result to this path; otherwise defaults to
        `data_dir() / "patients_zone_timestamps.csv"`.

    Returns
    -------
    Path
        Path to the written CSV file.
    """
    root_folder = Path(root_folder)
    rows: List[list[float]] = []

    for patient_id in os.listdir(root_folder):
        patient_path = root_folder / patient_id
        if not patient_path.is_dir():
            continue

        seg_file = patient_path / f"{patient_id}{segmented_suffix}"
        if not seg_file.exists():
            print(f"[zones] Segmented file not found for {patient_id}: {seg_file}")
            continue

        try:
            flat_values = build_zone_timestamps_for_patient(seg_file, zone_order=zone_order)
            rows.append([patient_id] + flat_values)
        except Exception as exc:
            print(f"[zones] Error processing {seg_file}: {exc}")

    # Build column names
    columns = ["Patient_ID"]
    for zone in zone_order:
        columns.extend([f"Start_{zone}", f"End_{zone}"])

    df = pd.DataFrame(rows, columns=columns)

    if output_csv is None:
        output_csv = data_dir() / "patients_zone_timestamps.csv"
    else:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_csv, index=False)
    print(f"[zones] Zone timestamp table saved to: {output_csv}")
    return output_csv
