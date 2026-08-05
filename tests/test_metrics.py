import pandas as pd

from src.metrics import (
    add_change_metrics,
    add_participation_metrics,
    build_ranking,
    estimate_status_mix,
    safe_change,
    value_scenario,
)


def sample():
    return pd.DataFrame([
        {"school_year": "2024/2025", "district_number": "001", "district_name": "A", "non_resident_enrolment": 10, "total_enrolment": 100},
        {"school_year": "2025/2026", "district_number": "001", "district_name": "A", "non_resident_enrolment": 15, "total_enrolment": 120},
        {"school_year": "2024/2025", "district_number": "002", "district_name": "B", "non_resident_enrolment": 20, "total_enrolment": 200},
        {"school_year": "2025/2026", "district_number": "002", "district_name": "B", "non_resident_enrolment": 18, "total_enrolment": 210},
    ])


def test_safe_change_handles_zero():
    assert safe_change(15, 10) == 50
    assert safe_change(15, 0) is None


def test_change_and_ranking():
    changed = add_change_metrics(sample(), "non_resident_enrolment", "total_enrolment")
    assert changed.loc[(changed.district_number == "001") & (changed.school_year == "2025/2026"), "yoy_pct"].iloc[0] == 50
    ranked = build_ranking(sample(), "non_resident_enrolment", "total_enrolment")
    assert ranked.iloc[0]["district_number"] == "002"
    assert ranked.iloc[0]["provincial_rank"] == 1


def test_participation_metrics_are_observed_ratios():
    result = add_participation_metrics(pd.DataFrame([
        {"non_resident_enrolment": 100, "non_resident_fte": 80},
    ]))
    assert result.loc[0, "fte_intensity_pct"] == 80
    assert result.loc[0, "fte_gap"] == 20


def test_status_mix_and_value_scenario():
    mix = estimate_status_mix(headcount=100, fte=80, part_time_load=.5)
    assert mix["full_time"] == 60
    assert mix["part_time"] == 40
    value = value_scenario(mix, full_time_value=20_000, part_time_value=5_000, conversion_rate=.25)
    assert value["baseline_value"] == 1_400_000
    assert value["converted_students"] == 10
    assert value["conversion_uplift"] == 150_000


def test_status_mix_rejects_impossible_assumption():
    assert estimate_status_mix(headcount=100, fte=40, part_time_load=.75) is None
