from pathlib import Path
import gait_data_pipeline as gdp
from gait_data_pipeline.patients import run_patient_etl, load_valid_patient_ids
from gait_data_pipeline.joints import jointdata_etl
from gait_data_pipeline.filtering import run_filtering_pipeline
from gait_data_pipeline.zones import run_segmentation_for_all_patients, build_zone_timestamp_table
from gait_data_pipeline.features import build_zone_summary


def main():
    print("Package imported OK.")
    print("Submodules:", gdp.patients, gdp.joints, gdp.filtering, gdp.zones, gdp.features)

    # === adjust these paths to your actual layout if needed ===
    project_root = Path(__file__).resolve().parents[1]  # gait_data_pipeline/
    patients_root = project_root / "patients"

    # hospital-wide patient list
    hospital_csv = patients_root / "Selby War Memorial Hospital_patients.csv"

    if not hospital_csv.exists():
        raise FileNotFoundError(f"Hospital patient CSV not found: {hospital_csv}")

    # 1) Build patient parquet
    print("\n[1] Running patient ETL...")
    patient_parquet = run_patient_etl(hospital_csv)
    print("Patient parquet:", patient_parquet)

    # 2) Joint ETL: combined_joint_data.csv
    print("\n[2] Running joint ETL...")
    valid_ids = load_valid_patient_ids(hospital_csv)
    joint_csv = jointdata_etl(valid_ids)
    print("Combined joint data CSV:", joint_csv)

    # 3) Segment speed for all patients (expects speed files under patients/<id>/)
    print("\n[3] Segmenting speed for all patients...")
    run_segmentation_for_all_patients(root_folder=patients_root, n_bkps=6)

    # 4) Build patients_zone_timestamps.csv
    print("\n[4] Building zone timestamp table...")
    zone_csv = build_zone_timestamp_table(root_folder=patients_root)
    print("Zone timestamp CSV:", zone_csv)

    # 5) Filter joint data by IDs in zone file
    print("\n[5] Filtering joint data...")
    filtered_joint_csv = run_filtering_pipeline(
        zone_file=zone_csv,
        joint_file=joint_csv,
    )
    print("Filtered joint data CSV:", filtered_joint_csv)

    # 6) Compute zone-level gait summary
    print("\n[6] Building zone-level gait summary...")
    summary_df = build_zone_summary(
        joint_csv=filtered_joint_csv,
        zone_interval_csv=zone_csv,
    )
    print("Summary shape:", summary_df.shape)

    # Optionally write a separate CSV with Date attached (if you want)
    # from gait_data_pipeline.features import attach_date_to_summary
    # joint_df = pd.read_csv(filtered_joint_csv)
    # summary_with_date = attach_date_to_summary(summary_df, joint_df)
    # out_with_date = patient_parquet.parent / "zones_summary_with_date.csv"
    # summary_with_date.to_csv(out_with_date, index=False)
    # print("Summary with date:", out_with_date)


if __name__ == "__main__":
    main()
