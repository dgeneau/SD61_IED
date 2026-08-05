# B.C. International Enrolment Explorer

A Streamlit dashboard for exploring non-resident enrolment across B.C. public school districts. The analytical proxy is explicitly calculated as total enrolment minus resident enrolment using the official B.C. Student Enrolment and FTE by Grade dataset.

The Participation & Value tab compares headcount with FTE, tracks participation intensity, separates elementary and secondary rollups, and provides an assumption-driven full-time/part-time value scenario. Scenario outputs are estimates, not observed student-status or revenue data.

## Run locally

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The app downloads the current 2020/21–2025/26 source extract and caches it for 24 hours. For offline operation, save the official CSV as `data/raw/bc_enrolment.csv`.

## Test

```bash
pytest -q
```
