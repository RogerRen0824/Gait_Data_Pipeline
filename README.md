## Data Privacy Notice

This package was developed for local processing of sensitive clinical gait data.  
The original patient-level datasets are not included in this repository due to privacy, ethics, and data protection requirements.

The repository is intended to demonstrate the package structure, processing logic, and feature engineering workflow. All real data processing was performed locally.



# gait-data-pipeline

A small Python package that provides a **data pipeline for clinical gait / joint movement data**.

The focus is on **ETL and feature engineering only**:

- loading and cleaning patient & joint data,
- filtering joint data by patient IDs,
- segmenting speed signals into walking zones,
- computing zone-level gait parameters (speed, cadence, stride length, ROM, etc.).

Model training / ML is intentionally left outside this package (e.g. in notebooks).

---

## Project structure

```text
gait_data_pipeline/
├── src/
│   └── gait_data_pipeline/
│       ├── __init__.py
│       ├── paths.py         # path helpers for project root / Data / patients
│       ├── patients.py      # patient-level ETL (df.parquet.gzip)
│       ├── joints.py        # joint movement ETL (combined_joint_data.csv)
│       ├── filtering.py     # filter joint data by patient IDs
│       ├── zones.py         # speed segmentation & zone timestamps
│       └── features.py      # zone-level gait parameters & summaries
├── pyproject.toml
└── README.md
