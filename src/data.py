from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests


DATA_CATALOGUE_URL = "https://catalogue.data.gov.bc.ca/dataset/2c53729a-2453-4633-92f3-6876a45f8bc4"
DATA_URL = (
    "https://catalogue.data.gov.bc.ca/dataset/2c53729a-2453-4633-92f3-6876a45f8bc4/"
    "resource/e2debe69-0d03-492f-b2dc-656fbe01cd38/download/"
    "student_enrolment_and_fte_2020-21_to_2025_26.csv"
)
DEFINITIONS_URL = (
    "https://catalogue.data.gov.bc.ca/dataset/2c53729a-2453-4633-92f3-6876a45f8bc4/"
    "resource/274bdfac-f0c1-478b-af1d-981697d2b684/download/"
    "student-enrolment-and-fte-by-grade-field-definitions-2024-12.pdf"
)
LOCAL_DATA_PATH = Path("data/raw/bc_enrolment.csv")

REQUIRED_COLUMNS = {
    "SCHOOL_YEAR",
    "DATA_LEVEL",
    "PUBLIC_OR_INDEPENDENT",
    "DISTRICT_NUMBER",
    "DISTRICT_NAME",
    "FACILITY_TYPE",
    "GRADE",
    "TOTAL_ENROLMENT",
    "RESIDENT_ENROLMENT",
    "TOTAL_FTE",
    "RESIDENT_FTE",
}


class DataLoadError(RuntimeError):
    """Raised when the public dataset cannot be loaded or validated."""


def _source_bytes(timeout: int = 60) -> tuple[bytes | Path, str]:
    if LOCAL_DATA_PATH.exists():
        return LOCAL_DATA_PATH, f"Local snapshot: {LOCAL_DATA_PATH}"
    try:
        response = requests.get(DATA_URL, timeout=timeout)
        response.raise_for_status()
        return response.content, "B.C. Data Catalogue · current extract (2020/21–2025/26)"
    except requests.RequestException as exc:
        raise DataLoadError(f"Could not download {DATA_URL}\n{exc}") from exc


def _read_csv(source: bytes | Path) -> pd.DataFrame:
    handle = source if isinstance(source, Path) else BytesIO(source)
    try:
        return pd.read_csv(handle, dtype=str, encoding="cp1252", low_memory=False)
    except Exception as exc:
        raise DataLoadError(f"The source CSV could not be parsed: {exc}") from exc


def clean_enrolment(raw: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS.difference(raw.columns)
    if missing:
        raise DataLoadError(f"Source schema is missing required columns: {', '.join(sorted(missing))}")

    data = raw[
        raw["DATA_LEVEL"].eq("District Level")
        & raw["PUBLIC_OR_INDEPENDENT"].eq("Public School")
        & raw["FACILITY_TYPE"].eq("All Facility Types")
        & raw["GRADE"].isin(["All Grades", "All Elementary", "All Secondary"])
    ].copy()
    if data.empty:
        raise DataLoadError("No public district-level grade rollups / All Facility Types records were found.")

    numeric = ["TOTAL_ENROLMENT", "RESIDENT_ENROLMENT", "TOTAL_FTE", "RESIDENT_FTE"]
    for column in numeric:
        data[column] = pd.to_numeric(data[column].replace({"Msk": pd.NA, "": pd.NA}), errors="coerce")

    data["DISTRICT_NUMBER"] = data["DISTRICT_NUMBER"].str.replace(r"\.0$", "", regex=True).str.zfill(3)
    data["non_resident_enrolment"] = data["TOTAL_ENROLMENT"] - data["RESIDENT_ENROLMENT"]
    data["non_resident_fte"] = data["TOTAL_FTE"] - data["RESIDENT_FTE"]
    for column in ["non_resident_enrolment", "non_resident_fte"]:
        data.loc[data[column] < 0, column] = pd.NA

    data = data.rename(
        columns={
            "SCHOOL_YEAR": "school_year",
            "DISTRICT_NUMBER": "district_number",
            "DISTRICT_NAME": "district_name",
            "TOTAL_ENROLMENT": "total_enrolment",
            "RESIDENT_ENROLMENT": "resident_enrolment",
            "TOTAL_FTE": "total_fte",
            "RESIDENT_FTE": "resident_fte",
            "GRADE": "grade_band",
        }
    )
    keep = [
        "school_year", "district_number", "district_name", "grade_band", "total_enrolment",
        "resident_enrolment", "non_resident_enrolment", "total_fte",
        "resident_fte", "non_resident_fte",
    ]
    result = data[keep].sort_values(["school_year", "district_number", "grade_band"]).reset_index(drop=True)
    duplicates = result.duplicated(["school_year", "district_number", "grade_band"])
    if duplicates.any():
        raise DataLoadError("Duplicate district-year rollups were found; aggregation was stopped to avoid double-counting.")
    return result


def load_bc_enrolment() -> tuple[pd.DataFrame, dict]:
    source, source_name = _source_bytes()
    data = clean_enrolment(_read_csv(source))
    metadata = {
        "source_name": source_name,
        "source_updated": "March 19, 2026",
        "definitions_url": DEFINITIONS_URL,
        "loaded_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z"),
    }
    return data, metadata
