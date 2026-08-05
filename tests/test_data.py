import pandas as pd
import pytest

from src.data import DataLoadError, clean_enrolment


def row(**overrides):
    base = {
        "SCHOOL_YEAR": "2025/2026", "DATA_LEVEL": "District Level",
        "PUBLIC_OR_INDEPENDENT": "Public School", "DISTRICT_NUMBER": "61",
        "DISTRICT_NAME": "Greater Victoria", "FACILITY_TYPE": "All Facility Types",
        "GRADE": "All Grades", "TOTAL_ENROLMENT": "200", "RESIDENT_ENROLMENT": "150",
        "TOTAL_FTE": "190", "RESIDENT_FTE": "145",
    }
    base.update(overrides)
    return base


def test_clean_enrolment_selects_rollup_and_derives_non_resident():
    raw = pd.DataFrame([row(), row(GRADE="12", TOTAL_ENROLMENT="20")])
    clean = clean_enrolment(raw)
    assert len(clean) == 1
    assert clean.loc[0, "district_number"] == "061"
    assert clean.loc[0, "grade_band"] == "All Grades"
    assert clean.loc[0, "non_resident_enrolment"] == 50
    assert clean.loc[0, "non_resident_fte"] == 45


def test_masked_values_remain_missing():
    clean = clean_enrolment(pd.DataFrame([row(TOTAL_ENROLMENT="Msk")]))
    assert pd.isna(clean.loc[0, "non_resident_enrolment"])


def test_duplicate_rollups_are_rejected():
    with pytest.raises(DataLoadError, match="Duplicate"):
        clean_enrolment(pd.DataFrame([row(), row()]))


def test_grade_band_rollups_are_retained_without_detailed_grades():
    raw = pd.DataFrame([
        row(),
        row(GRADE="All Elementary", TOTAL_ENROLMENT="80", RESIDENT_ENROLMENT="70"),
        row(GRADE="All Secondary", TOTAL_ENROLMENT="120", RESIDENT_ENROLMENT="80"),
        row(GRADE="12"),
    ])
    clean = clean_enrolment(raw)
    assert set(clean["grade_band"]) == {"All Grades", "All Elementary", "All Secondary"}
    assert len(clean) == 3
