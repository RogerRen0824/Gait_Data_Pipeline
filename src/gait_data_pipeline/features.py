from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from numpy.linalg import norm

from .paths import data_dir


# ========= Low-level helper functions =========

def parse_joint_position(position_str: str) -> np.ndarray:
    """
    Parse a string-encoded joint position into a numpy array in meters.

    The input is expected to look like: "['x1', 'y1', 'z1', ...]".
    Values are assumed to be in millimetres and converted to metres.
    """
    position_str = position_str.strip("[]")
    if not position_str:
        return np.array([], dtype=float)
    position_values = [float(val.strip("'")) for val in position_str.split(", ")]
    return np.array(position_values, dtype=float) / 1000.0  # mm -> m


def convert_timestamp_to_seconds(timestamp_str: str) -> float:
    """
    Convert a 'HH:MM:SS.sss' timestamp string into seconds.
    """
    h, m, s = map(float, timestamp_str.split(":"))
    return h * 3600.0 + m * 60.0 + s


def detect_increasing_segments(data: np.ndarray) -> list[tuple[int, int]]:
    """
    Detect contiguous index segments where the signal is strictly increasing.

    Returns
    -------
    list of (start_idx, end_idx) pairs
        Each pair marks the start and end indices (inclusive) of an
        increasing run in `data`.
    """
    segments: list[tuple[int, int]] = []
    for i in range(1, len(data)):
        if data[i] > data[i - 1]:
            if not segments or segments[-1][1] != i - 1:
                segments.append((i - 1, i))
            else:
                segments[-1] = (segments[-1][0], i)
    return segments


def calculate_speed(
    segments: Iterable[tuple[int, int]],
    foot_z: np.ndarray,
    time_stamps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute speed values for each increasing segment of the foot Z signal.

    Parameters
    ----------
    segments : iterable of (start_idx, end_idx)
        Index ranges for increasing segments.
    foot_z : np.ndarray
        Vertical position (Z) values.
    time_stamps : np.ndarray
        Time values in seconds.

    Returns
    -------
    speeds : np.ndarray
        Speed values (m/s) for each segment.
    speed_times : np.ndarray
        Representative time stamp (segment midpoint) for each speed.
    """
    speeds: list[float] = []
    speed_times: list[float] = []

    for start_idx, end_idx in segments:
        max_z = foot_z[start_idx]
        min_z = foot_z[end_idx]
        max_time = time_stamps[start_idx]
        min_time = time_stamps[end_idx]
        time_diff = min_time - max_time
        if time_diff > 0:
            speed = abs((max_z - min_z) / time_diff)
            avg_time = 0.5 * (max_time + min_time)
            speeds.append(float(speed))
            speed_times.append(float(avg_time))

    return np.asarray(speeds, dtype=float), np.asarray(speed_times, dtype=float)


def calculate_step_length(
    z_values: np.ndarray,
    time_stamps: np.ndarray,  # kept for signature compatibility, not used directly
) -> float:
    """
    Estimate median step length from peaks/valleys of a Z signal,
    using IQR-based outlier filtering.
    """
    peaks, _ = find_peaks(z_values)
    valleys, _ = find_peaks(-z_values)
    all_indices = np.sort(np.concatenate([peaks, valleys]))

    step_lengths: list[float] = []
    for i in range(1, len(all_indices)):
        idx1, idx2 = all_indices[i - 1], all_indices[i]
        z1, z2 = z_values[idx1], z_values[idx2]
        length = abs(z2 - z1)
        if length > 0.01:  # discard very small oscillations
            step_lengths.append(float(length))

    if not step_lengths:
        return float("nan")

    q1, q3 = np.percentile(step_lengths, [25, 75])
    iqr = q3 - q1
    filtered = [s for s in step_lengths if (q1 - 1.5 * iqr) <= s <= (q3 + 1.5 * iqr)]
    if filtered:
        return float(np.median(filtered))
    return float(np.median(step_lengths))


def calculate_cadence(
    z_values: np.ndarray,
    time_stamps: np.ndarray,
    start_time: float,
    end_time: float,
) -> float:
    """
    Compute cadence (steps per minute) within [start_time, end_time].
    """
    peaks, _ = find_peaks(z_values)
    valleys, _ = find_peaks(-z_values)
    all_indices = np.sort(np.concatenate([peaks, valleys]))
    step_times = time_stamps[all_indices]
    step_count_in_zone = sum(start_time <= t <= end_time for t in step_times)
    duration = end_time - start_time
    if duration > 0:
        return float((step_count_in_zone / duration) * 60.0)
    return float("nan")


def calculate_gait_cycle(
    z_values: np.ndarray,
    time_stamps: np.ndarray,
    start_time: float,
    end_time: float,
) -> float:
    """
    Compute average gait cycle duration (seconds) within [start_time, end_time].
    """
    peaks, _ = find_peaks(z_values)
    valleys, _ = find_peaks(-z_values)
    all_indices = np.sort(np.concatenate([peaks, valleys]))
    step_times = [t for t in time_stamps[all_indices] if start_time <= t <= end_time]
    if len(step_times) >= 2:
        gait_cycles = np.diff(step_times)
        if len(gait_cycles) > 0:
            return float(np.mean(gait_cycles))
    return float("nan")


def compute_vectors(
    pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build thigh and shank vectors for left/right legs from the joint position array.

    The indexing follows the original dataset layout used in the notebook.
    """
    right_knee = np.array(pos[12:15], dtype=float)
    left_knee = np.array(pos[15:18], dtype=float)
    right_ankle = np.array(pos[6:9], dtype=float)
    left_ankle = np.array(pos[9:12], dtype=float)
    right_hip = np.array(pos[18:21], dtype=float)
    left_hip = np.array(pos[21:24], dtype=float)

    thigh_vector_right = right_hip - right_knee
    shank_vector_right = right_ankle - right_knee
    thigh_vector_left = left_hip - left_knee
    shank_vector_left = left_ankle - left_knee

    return thigh_vector_right, shank_vector_right, thigh_vector_left, shank_vector_left


def calculate_angles(df_zone: pd.DataFrame) -> tuple[float, float, float, float, float, float]:
    """
    Compute inclination angles, coronal angles, and knee ROM ranges for a given zone.

    Returns
    -------
    (left_inclination_range, right_inclination_range,
     left_coronal_range, right_coronal_range,
     left_knee_rom_range, right_knee_rom_range)
    """
    left_inclination_angles: list[float] = []
    right_inclination_angles: list[float] = []
    left_coronal_angles: list[float] = []
    right_coronal_angles: list[float] = []
    left_knee_roms: list[float] = []
    right_knee_roms: list[float] = []

    def safe_norm(v: np.ndarray, eps: float = 1e-8) -> float:
        n = norm(v)
        return float(n if n > eps else eps)

    for pos in df_zone["JointPosition"]:
        try:
            t_r, s_r, t_l, s_l = compute_vectors(pos)

            # Sagittal plane (YZ) tilt angle relative to vertical (Y):
            def sagittal_inclination(v: np.ndarray) -> float:
                vy, vz = float(v[1]), float(v[2])
                return float(np.degrees(np.arctan2(abs(vz), abs(vy))))

            inc_r = sagittal_inclination(t_r)
            inc_l = sagittal_inclination(t_l)
            right_inclination_angles.append(inc_r)
            left_inclination_angles.append(inc_l)

            # Coronal plane (XY) tilt angle relative to vertical (Y):
            def coronal_tilt(v: np.ndarray) -> float:
                vx, vy = float(v[0]), float(v[1])
                return float(np.degrees(np.arctan2(abs(vx), abs(vy))))

            cor_r = coronal_tilt(t_r)
            cor_l = coronal_tilt(t_l)
            right_coronal_angles.append(cor_r)
            left_coronal_angles.append(cor_l)

            # Knee ROM in sagittal plane (flexion/extension angle between thigh and shank)
            def angle_between_in_sagittal(a: np.ndarray, b: np.ndarray) -> float:
                a_yz = np.array([0.0, float(a[1]), float(a[2])], dtype=float)
                b_yz = np.array([0.0, float(b[1]), float(b[2])], dtype=float)
                a_n = a_yz / safe_norm(a_yz)
                b_n = b_yz / safe_norm(b_yz)
                cosv = np.clip(np.dot(a_n, b_n), -1.0, 1.0)
                return float(np.degrees(np.arccos(cosv)))

            rom_r = angle_between_in_sagittal(t_r, s_r)
            rom_l = angle_between_in_sagittal(t_l, s_l)
            right_knee_roms.append(rom_r)
            left_knee_roms.append(rom_l)

        except Exception:
            left_inclination_angles.append(np.nan)
            right_inclination_angles.append(np.nan)
            left_coronal_angles.append(np.nan)
            right_coronal_angles.append(np.nan)
            left_knee_roms.append(np.nan)
            right_knee_roms.append(np.nan)

    def remove_outliers_and_range(data: list[float]) -> float:
        arr = np.array(data, dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) == 0:
            return float("nan")
        q1, q3 = np.percentile(arr, [25, 75])
        iqr = q3 - q1
        filtered = arr[(arr >= q1 - 1.5 * iqr) & (arr <= q3 + 1.5 * iqr)]
        if len(filtered) > 0:
            return float(np.ptp(filtered))
        return float(np.ptp(arr))

    left_inclination_range = remove_outliers_and_range(left_inclination_angles)
    right_inclination_range = remove_outliers_and_range(right_inclination_angles)
    left_coronal_range = remove_outliers_and_range(left_coronal_angles)
    right_coronal_range = remove_outliers_and_range(right_coronal_angles)
    left_knee_rom_range = remove_outliers_and_range(left_knee_roms)
    right_knee_rom_range = remove_outliers_and_range(right_knee_roms)

    return (
        left_inclination_range,
        right_inclination_range,
        left_coronal_range,
        right_coronal_range,
        left_knee_rom_range,
        right_knee_rom_range,
    )


def calculate_step_symmetry(
    left_steps: np.ndarray,
    right_steps: np.ndarray,
) -> float:
    """
    Compute a simple step symmetry metric based on the counts of left/right steps.
    """
    if left_steps.size > 0 and right_steps.size > 0:
        diff = float(len(left_steps) - len(right_steps))
        total = float(len(left_steps) + len(right_steps))
        return diff / total if total > 0 else float("nan")
    return float("nan")


def calculate_stance_phase_ratio(
    z_values: np.ndarray,
    time_stamps: np.ndarray,
    start_time: float,
    end_time: float,
) -> float:
    """
    Compute stance phase ratio as (stance_time / total_duration) within [start_time, end_time].
    """
    valleys, _ = find_peaks(-z_values)
    if len(valleys) >= 2:
        swing_times = np.diff(time_stamps[valleys])
        swing_sum = float(np.sum(swing_times))
    else:
        swing_sum = 0.0

    duration = end_time - start_time
    if duration <= 0:
        return float("nan")

    stance_time = duration - swing_sum
    if stance_time < 0:
        return float("nan")

    return stance_time / duration


# ========= High-level API: build zone summary =========

def build_zone_summary(
    joint_csv: str | Path,
    zone_interval_csv: str | Path,
    output_csv: str | Path | None = None,
    speed_min: float = 0.1,
    speed_max: float = 1.5,
) -> pd.DataFrame:
    """
    Build per-zone gait summary for each patient.

    This refactors the main script logic in `calculate_parameters.ipynb`:
    1. Load filtered joint data (positions, timestamps).
    2. Compute per-patient speed time series (with basic filtering).
    3. Load zone interval definitions from `patients_zone_timestamps.csv`.
    4. For each patient × zone, compute:
       - Speed (median)
       - StrideLength
       - Cadence
       - GaitCycle
       - Left/Right InclinationAngle (range)
       - Left/Right CoronalAngle (range)
       - Left/Right KneeROM (range)
       - StepSymmetry
       - StancePhaseRatio
    5. Optionally write summary to CSV.
    """
    joint_csv = Path(joint_csv)
    zone_interval_csv = Path(zone_interval_csv)

    # 1. Load and preprocess joint data
    df = pd.read_csv(joint_csv)
    df.columns = df.columns.str.strip()
    df["Time"] = df["Timestamp"].apply(convert_timestamp_to_seconds)
    df["JointPosition"] = df["JointPosition"].apply(parse_joint_position)
    df["LeftFootZ"] = df["JointPosition"].apply(lambda x: x[2])
    df["RightFootZ"] = df["JointPosition"].apply(lambda x: x[5])

    # 2. Per-patient speed and z-data
    patient_speeds: dict[str, list[tuple[float, float]]] = {}
    patient_zdata: dict[str, pd.DataFrame] = {}

    for patient_id in df["ID"].unique():
        patient_data = df[df["ID"] == patient_id]
        time_stamps = patient_data["Time"].values
        left_foot_z = patient_data["LeftFootZ"].values
        right_foot_z = patient_data["RightFootZ"].values

        left_segments = detect_increasing_segments(left_foot_z)
        right_segments = detect_increasing_segments(right_foot_z)

        left_speeds, left_times = calculate_speed(left_segments, left_foot_z, time_stamps)
        right_speeds, right_times = calculate_speed(right_segments, right_foot_z, time_stamps)

        combined = sorted(
            list(zip(left_times, left_speeds)) + list(zip(right_times, right_speeds)),
            key=lambda ts: ts[0],
        )
        if not combined:
            continue

        times, speeds = zip(*combined)
        filtered = [
            (float(t), float(s))
            for t, s in zip(times, speeds)
            if speed_min <= s <= speed_max
        ]
        if not filtered:
            continue

        patient_speeds[str(patient_id)] = filtered
        patient_zdata[str(patient_id)] = patient_data[
            ["Time", "LeftFootZ", "RightFootZ", "JointPosition"]
        ]

    # 3. Load zone definitions
    zones_df = pd.read_csv(zone_interval_csv)
    zones_df.columns = zones_df.columns.str.strip()
    zone_names = ["Low_BF", "Mid_BF", "High_BF", "High_NoBF", "Mid_NoBF", "Low_NoBF"]

    summary_data: list[list[object]] = []

    for _, row in zones_df.iterrows():
        patient_id = str(row["Patient_ID"]).strip()
        if patient_id not in patient_speeds or patient_id not in patient_zdata:
            continue

        time_speed_pairs = patient_speeds[patient_id]
        zdata = patient_zdata[patient_id]
        zone_results: list[float] = []

        for zone in zone_names:
            start = float(row[f"Start_{zone}"])
            end = float(row[f"End_{zone}"])

            # speed within this interval
            zone_speed_data = [s for t, s in time_speed_pairs if start <= t <= end]
            median_speed = float(np.median(zone_speed_data)) if zone_speed_data else float("nan")

            # Z-data for this interval
            zone_zdata = zdata[(zdata["Time"] >= start) & (zdata["Time"] <= end)]
            if not zone_zdata.empty:
                left_stride = calculate_step_length(
                    zone_zdata["LeftFootZ"].values,
                    zone_zdata["Time"].values,
                )
                right_stride = calculate_step_length(
                    zone_zdata["RightFootZ"].values,
                    zone_zdata["Time"].values,
                )
                stride_length = float(np.nanmean([left_stride, right_stride]))
            else:
                stride_length = float("nan")

            left_z = zone_zdata["LeftFootZ"].values
            right_z = zone_zdata["RightFootZ"].values
            time_array = zone_zdata["Time"].values

            cadence = float(
                np.nanmean(
                    [
                        calculate_cadence(left_z, time_array, start, end),
                        calculate_cadence(right_z, time_array, start, end),
                    ]
                )
            )
            gait_cycle = float(
                np.nanmean(
                    [
                        calculate_gait_cycle(left_z, time_array, start, end),
                        calculate_gait_cycle(right_z, time_array, start, end),
                    ]
                )
            )

            (
                left_inclination_range,
                right_inclination_range,
                left_coronal_range,
                right_coronal_range,
                left_knee_rom_range,
                right_knee_rom_range,
            ) = calculate_angles(zone_zdata)

            step_symmetry = calculate_step_symmetry(
                find_peaks(left_z)[0],
                find_peaks(right_z)[0],
            )

            stance_phase_ratio = float(
                np.nanmean(
                    [
                        calculate_stance_phase_ratio(left_z, time_array, start, end),
                        calculate_stance_phase_ratio(right_z, time_array, start, end),
                    ]
                )
            )

            zone_results.extend(
                [
                    median_speed,
                    stride_length,
                    cadence,
                    gait_cycle,
                    left_inclination_range,
                    right_inclination_range,
                    left_coronal_range,
                    right_coronal_range,
                    left_knee_rom_range,
                    right_knee_rom_range,
                    step_symmetry,
                    stance_phase_ratio,
                ]
            )

        summary_data.append([patient_id] + zone_results)

    metrics = [
        "Speed",
        "StrideLength",
        "Cadence",
        "GaitCycle",
        "Left_InclinationAngle",
        "Right_InclinationAngle",
        "Left_CoronalAngle",
        "Right_CoronalAngle",
        "Left_KneeROM",
        "Right_KneeROM",
        "StepSymmetry",
        "StancePhaseRatio",
    ]

    cols = ["Patient_ID"]
    for zone in zone_names:
        for metric in metrics:
            cols.append(f"{zone}_{metric}")

    summary_df = pd.DataFrame(summary_data, columns=cols)

    # Write to CSV if requested
    if output_csv is None:
        output_csv = data_dir() / "zones_summary.csv"
    else:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)

    summary_df.to_csv(output_csv, index=False)
    return summary_df


# ========= Optional helpers for post-processing =========

def clean_np_wrappers_in_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove 'np.float64(x)' wrappers from string cells in zone columns,
    matching the cleaning done in the second cell of the notebook.
    """
    import re

    def clean_np_float64(s):
        if isinstance(s, str):
            return re.sub(r"np\.float64\(([^)]+)\)", r"\1", s)
        return s

    df = df.copy()
    zone_cols = [col for col in df.columns if col.startswith("Zone")]
    for col in zone_cols:
        df[col] = df[col].apply(clean_np_float64)
    return df


def attach_date_to_summary(
    summary_df: pd.DataFrame,
    joint_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Attach a 'Date' column to the summary based on the first occurrence
    of each ID in the joint data, and move it next to Patient_ID.
    """
    id_date_df = joint_df[["ID", "Date"]].drop_duplicates()
    id_date_df["Date"] = id_date_df["Date"].astype(str).str[:10]
    id_to_date = dict(zip(id_date_df["ID"], id_date_df["Date"]))

    df = summary_df.copy()
    df["Date"] = df["Patient_ID"].map(id_to_date)
    cols = ["Patient_ID", "Date"] + [
        col for col in df.columns if col not in ["Patient_ID", "Date"]
    ]
    return df[cols]
