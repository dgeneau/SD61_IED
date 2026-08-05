from __future__ import annotations

import pandas as pd


def safe_change(current: float | None, previous: float | None) -> float | None:
    if current is None or previous is None or pd.isna(current) or pd.isna(previous) or previous == 0:
        return None
    return (current / previous - 1) * 100


def district_year_summary(data: pd.DataFrame, metric_col: str, total_col: str) -> pd.DataFrame:
    result = data[["school_year", "district_number", "district_name", metric_col, total_col]].copy()
    result["district_label"] = "SD" + result["district_number"].str.lstrip("0") + " · " + result["district_name"]
    return result.sort_values(["district_number", "school_year"]).reset_index(drop=True)


def add_change_metrics(data: pd.DataFrame, metric_col: str, total_col: str) -> pd.DataFrame:
    result = data.sort_values(["district_number", "school_year"]).copy()
    result["share_pct"] = result[metric_col] / result[total_col] * 100
    result["yoy_pct"] = result.groupby("district_number")[metric_col].pct_change(fill_method=None) * 100
    return result


def build_ranking(data: pd.DataFrame, metric_col: str, total_col: str) -> pd.DataFrame:
    summary = add_change_metrics(district_year_summary(data, metric_col, total_col), metric_col, total_col)
    years = sorted(summary["school_year"].unique())
    latest = summary[summary["school_year"] == years[-1]].copy()
    first = summary[summary["school_year"] == years[0]][["district_number", metric_col]].rename(columns={metric_col: "first_value"})
    latest = latest.merge(first, on="district_number", how="left")
    latest["period_change_pct"] = (latest[metric_col] / latest["first_value"] - 1) * 100
    latest.loc[latest["first_value"].eq(0), "period_change_pct"] = pd.NA
    latest["provincial_rank"] = latest[metric_col].rank(method="min", ascending=False, na_option="bottom").astype("Int64")
    return latest.sort_values([metric_col, "district_name"], ascending=[False, True]).reset_index(drop=True)


def add_participation_metrics(data: pd.DataFrame) -> pd.DataFrame:
    """Add observed FTE intensity and gap without inferring student status."""
    result = data.copy()
    result["fte_intensity_pct"] = result["non_resident_fte"] / result["non_resident_enrolment"] * 100
    result["fte_gap"] = result["non_resident_enrolment"] - result["non_resident_fte"]
    result.loc[result["non_resident_enrolment"].le(0), ["fte_intensity_pct", "fte_gap"]] = pd.NA
    return result


def estimate_status_mix(headcount: float, fte: float, part_time_load: float) -> dict[str, float] | None:
    """Estimate status mix under an explicit average part-time FTE assumption."""
    values = [headcount, fte, part_time_load]
    if any(pd.isna(value) for value in values) or headcount <= 0 or not 0 <= part_time_load < 1:
        return None
    estimated_part_time = (headcount - fte) / (1 - part_time_load)
    estimated_full_time = headcount - estimated_part_time
    if estimated_part_time < 0 or estimated_full_time < 0:
        return None
    return {
        "full_time": estimated_full_time,
        "part_time": estimated_part_time,
        "fte_intensity_pct": fte / headcount * 100,
        "fte_gap": headcount - fte,
    }


def value_scenario(
    status_mix: dict[str, float],
    full_time_value: float,
    part_time_value: float,
    conversion_rate: float,
) -> dict[str, float]:
    baseline = status_mix["full_time"] * full_time_value + status_mix["part_time"] * part_time_value
    conversions = status_mix["part_time"] * conversion_rate
    uplift = conversions * (full_time_value - part_time_value)
    return {
        "baseline_value": baseline,
        "value_per_student": baseline / (status_mix["full_time"] + status_mix["part_time"]),
        "converted_students": conversions,
        "conversion_uplift": uplift,
        "post_conversion_value": baseline + uplift,
    }
