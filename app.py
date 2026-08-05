from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import DATA_CATALOGUE_URL, DataLoadError, load_bc_enrolment
from src.metrics import (
    add_change_metrics,
    add_participation_metrics,
    build_ranking,
    district_year_summary,
    estimate_status_mix,
    safe_change,
    value_scenario,
)


st.set_page_config(
    page_title="B.C. International Enrolment Explorer",
    page_icon="🎓",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: #f3f6ff; }
    [data-testid="stHeader"] { background: rgba(243,246,255,.88); }
    [data-testid="stSidebar"] { background: #eaf0ff; border-right: 1px solid #d7e0fb; }
    .hero {
        padding: 1.05rem 1.5rem; border-radius: 18px; margin-bottom: 1rem;
        color: white; background: linear-gradient(115deg, #0b24ab 0%, #071766 100%);
        box-shadow: 0 12px 32px rgba(11,36,171,.20);
        overflow: hidden;
    }
    .hero-content { display: flex; align-items: center; gap: 1.35rem; }
    .hero-logo { width: 122px; height: 122px; object-fit: cover; flex: 0 0 auto; }
    .hero h1 { font-size: 2.05rem; margin: 0 0 .3rem 0; color: white; }
    .hero p { margin: 0; color: #e9edff; max-width: 850px; }
    .note { color: #56636f; font-size: .88rem; }
    div[data-testid="stMetric"] {
        background: white; padding: 1rem 1.1rem; border: 1px solid #dce4fb;
        border-top: 3px solid #0b24ab; border-radius: 14px;
        box-shadow: 0 4px 16px rgba(11,36,171,.06);
    }
    div[data-testid="stPlotlyChart"] { background: white; border-radius: 14px; }
    .stTabs [data-baseweb="tab-list"] { gap: .25rem; }
    .stTabs [aria-selected="true"] { color: #0b24ab !important; }
    @media (max-width: 700px) {
        .hero { padding: .9rem 1rem; }
        .hero-content { gap: .85rem; }
        .hero-logo { width: 84px; height: 84px; }
        .hero h1 { font-size: 1.45rem; }
        .hero p { font-size: .86rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


DATA_SCHEMA_VERSION = 2


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def get_data(schema_version: int) -> tuple[pd.DataFrame, dict]:
    # The version is intentionally part of the cache key. Increment it whenever
    # the cleaned dataframe schema changes so persisted Streamlit caches cannot
    # return an outdated shape.
    _ = schema_version
    return load_bc_enrolment()


def fmt_number(value: float | int | None, decimals: int = 0) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{value:,.{decimals}f}"


def fmt_percent(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{value:+.1f}%"


def fmt_currency(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "—"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    return f"${value:,.0f}"


logo_path = Path(__file__).parent / "assets" / "header-logo.png"
logo_data = base64.b64encode(logo_path.read_bytes()).decode("ascii")

st.markdown(
    f"""
    <div class="hero">
      <div class="hero-content">
        <img class="hero-logo" src="data:image/png;base64,{logo_data}" alt="Victoria International Education logo">
        <div>
          <h1>B.C. International Enrolment Explorer</h1>
          <p>Explore the scale, share, and trajectory of non-resident student enrolment across British Columbia public school districts.</p>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    with st.spinner("Loading the latest B.C. enrolment data…"):
        data, metadata = get_data(DATA_SCHEMA_VERSION)
except DataLoadError as exc:
    st.error("The official B.C. enrolment file could not be loaded.")
    st.code(str(exc))
    st.info("Check your internet connection, then use **Rerun**. A downloaded CSV can also be placed at `data/raw/bc_enrolment.csv`.")
    st.stop()

aggregate_data = data[data["grade_band"].eq("All Grades")].copy()

district_lookup = (
    aggregate_data[["district_number", "district_name"]]
    .drop_duplicates()
    .sort_values("district_number")
    .assign(label=lambda x: "SD" + x["district_number"].str.lstrip("0") + " · " + x["district_name"])
)
label_to_number = dict(zip(district_lookup["label"], district_lookup["district_number"]))
default_label = next((label for label, num in label_to_number.items() if num == "061"), district_lookup.iloc[0]["label"])

with st.sidebar:
    st.header("Explore the data")
    selected_labels = st.multiselect(
        "School districts",
        options=list(label_to_number),
        default=[default_label],
        max_selections=8,
        help="Select up to eight districts for a readable comparison.",
    )
    years = sorted(aggregate_data["school_year"].unique())
    selected_range = st.select_slider(
        "School years",
        options=years,
        value=(years[0], years[-1]),
    )
    measure_label = st.radio("Measure", ["Headcount", "Full-time equivalent (FTE)"], horizontal=True)
    display_mode = st.radio("Trend view", ["Count", "Share of enrolment", "Indexed growth"], horizontal=False)
    st.divider()
    st.caption(f"Source updated: {metadata['source_updated']}")
    st.link_button("View official dataset", DATA_CATALOGUE_URL, width="stretch")
    if st.button("Refresh source data", width="stretch"):
        st.cache_data.clear()
        st.rerun()

if not selected_labels:
    st.warning("Select at least one school district to begin.")
    st.stop()

selected_numbers = [label_to_number[label] for label in selected_labels]
year_mask = aggregate_data["school_year"].between(selected_range[0], selected_range[1])
filtered = aggregate_data[year_mask & aggregate_data["district_number"].isin(selected_numbers)].copy()

metric_col = "non_resident_enrolment" if measure_label == "Headcount" else "non_resident_fte"
total_col = "total_enrolment" if measure_label == "Headcount" else "total_fte"
summary = district_year_summary(filtered, metric_col, total_col)
latest_year = summary["school_year"].max()
latest = summary[summary["school_year"] == latest_year]
previous_years = sorted(summary["school_year"].unique())
previous_year = previous_years[-2] if len(previous_years) > 1 else None
previous = summary[summary["school_year"] == previous_year] if previous_year else summary.iloc[0:0]

latest_value = latest[metric_col].sum(min_count=1)
previous_value = previous[metric_col].sum(min_count=1) if previous_year else None
latest_total = latest[total_col].sum(min_count=1)
latest_share = latest_value / latest_total * 100 if latest_total else None
first_year = summary["school_year"].min()
first_value = summary.loc[summary["school_year"] == first_year, metric_col].sum(min_count=1)

k1, k2, k3, k4 = st.columns(4)
k1.metric(f"{latest_year} non-resident", fmt_number(latest_value, 1 if "fte" in metric_col else 0), fmt_percent(safe_change(latest_value, previous_value)), help=f"Change from {previous_year}" if previous_year else None)
k2.metric("Share of total enrolment", f"{latest_share:.2f}%" if latest_share is not None else "—")
k3.metric(f"Change since {first_year}", fmt_percent(safe_change(latest_value, first_value)))
k4.metric("Districts selected", len(selected_numbers), help="Selections are combined in the headline metrics.")

overview_tab, participation_tab, compare_tab, data_tab, method_tab = st.tabs(["Overview", "Participation & value", "District comparison", "Data table", "Methodology"])

with overview_tab:
    left, right = st.columns([1.65, 1])
    plot_data = summary.copy()
    if display_mode == "Share of enrolment":
        plot_data["display_value"] = plot_data[metric_col] / plot_data[total_col] * 100
        y_title, hover_suffix = "Share of total enrolment (%)", "%"
    elif display_mode == "Indexed growth":
        plot_data["display_value"] = plot_data.groupby("district_number")[metric_col].transform(lambda s: s / s.iloc[0] * 100 if s.iloc[0] else pd.NA)
        y_title, hover_suffix = "Index (first selected year = 100)", ""
    else:
        plot_data["display_value"] = plot_data[metric_col]
        y_title, hover_suffix = measure_label, ""

    with left:
        st.subheader("Enrolment trajectory")
        fig = px.line(
            plot_data,
            x="school_year",
            y="display_value",
            color="district_label",
            markers=True,
            labels={"school_year": "School year", "display_value": y_title, "district_label": "District"},
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig.update_traces(line={"width": 3}, marker={"size": 7}, hovertemplate="%{x}<br>%{y:,.2f}" + hover_suffix + "<extra>%{fullData.name}</extra>")
        fig.update_layout(legend_title_text="", hovermode="x unified", margin=dict(l=10, r=10, t=20, b=10), height=430)
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader(f"Latest district share · {latest_year}")
        latest_chart = latest.sort_values(metric_col)
        latest_chart["share"] = latest_chart[metric_col] / latest_chart[total_col] * 100
        bar = px.bar(
            latest_chart,
            x="share",
            y="district_label",
            orientation="h",
            text_auto=".2f",
            labels={"share": "Share (%)", "district_label": ""},
            color_discrete_sequence=["#0b24ab"],
        )
        bar.update_traces(texttemplate="%{x:.2f}%", hovertemplate="%{y}<br>%{x:.2f}%<extra></extra>")
        bar.update_layout(showlegend=False, margin=dict(l=5, r=15, t=20, b=10), height=430)
        st.plotly_chart(bar, width="stretch")

    st.caption("Non-resident is a transparent analytical proxy calculated as total enrolment minus resident enrolment; it is not an official international-student field.")

with participation_tab:
    st.subheader("Observed participation intensity")
    st.caption("FTE intensity shows how much full-time-equivalent participation is represented by each non-resident enrolment. It does not identify individual students as full- or part-time.")

    participation = add_participation_metrics(filtered)
    current_participation = participation[participation["school_year"].eq(latest_year)]
    observed_headcount = current_participation["non_resident_enrolment"].sum(min_count=1)
    observed_fte = current_participation["non_resident_fte"].sum(min_count=1)
    observed_intensity = observed_fte / observed_headcount * 100 if observed_headcount else None
    observed_gap = observed_headcount - observed_fte if observed_headcount else None

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Non-resident headcount", fmt_number(observed_headcount))
    p2.metric("Non-resident FTE", fmt_number(observed_fte, 1))
    p3.metric("FTE intensity", f"{observed_intensity:.1f}%" if observed_intensity is not None else "—", help="Non-resident FTE divided by non-resident headcount.")
    p4.metric("FTE gap", fmt_number(observed_gap, 1), help="Headcount minus FTE. This is not a count of part-time students.")

    trend_col, scatter_col = st.columns([1.35, 1])
    with trend_col:
        st.markdown("##### Intensity over time")
        intensity_trend = add_participation_metrics(filtered)
        intensity_trend["district_label"] = "SD" + intensity_trend["district_number"].str.lstrip("0") + " · " + intensity_trend["district_name"]
        intensity_fig = px.line(
            intensity_trend,
            x="school_year",
            y="fte_intensity_pct",
            color="district_label",
            markers=True,
            labels={"school_year": "School year", "fte_intensity_pct": "FTE intensity (%)", "district_label": "District"},
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        intensity_fig.add_hline(y=100, line_dash="dot", line_color="#7b8791", annotation_text="1.0 FTE per enrolment")
        intensity_fig.update_traces(line={"width": 3}, hovertemplate="%{x}<br>%{y:.1f}%<extra>%{fullData.name}</extra>")
        intensity_fig.update_layout(legend_title_text="", margin=dict(l=10, r=10, t=20, b=10), height=410)
        st.plotly_chart(intensity_fig, width="stretch")

    with scatter_col:
        st.markdown(f"##### District position · {latest_year}")
        province_latest = add_participation_metrics(aggregate_data[aggregate_data["school_year"].eq(latest_year)]).copy()
        province_latest = province_latest[province_latest["non_resident_enrolment"].ge(10)]
        province_latest["district_label"] = "SD" + province_latest["district_number"].str.lstrip("0") + " · " + province_latest["district_name"]
        province_latest["selected"] = province_latest["district_number"].isin(selected_numbers).map({True: "Selected", False: "Other districts"})
        scatter = px.scatter(
            province_latest,
            x="non_resident_enrolment",
            y="non_resident_fte",
            color="selected",
            hover_name="district_label",
            labels={"non_resident_enrolment": "Headcount", "non_resident_fte": "FTE", "selected": ""},
            color_discrete_map={"Selected": "#0b24ab", "Other districts": "#9aa9d6"},
        )
        max_axis = max(province_latest["non_resident_enrolment"].max(), province_latest["non_resident_fte"].max())
        scatter.add_trace(go.Scatter(x=[0, max_axis], y=[0, max_axis], mode="lines", line=dict(color="#7b8791", dash="dot"), name="FTE = headcount", hoverinfo="skip"))
        scatter.update_traces(marker={"size": 10, "opacity": .8})
        scatter.update_layout(margin=dict(l=10, r=10, t=20, b=10), height=410)
        st.plotly_chart(scatter, width="stretch")
        st.caption("Districts with fewer than 10 non-resident enrolments are excluded from the scatterplot.")

    st.markdown("##### Elementary and secondary profile")
    grade_profile = data[
        data["school_year"].eq(latest_year)
        & data["district_number"].isin(selected_numbers)
        & data["grade_band"].isin(["All Elementary", "All Secondary"])
    ].groupby("grade_band", as_index=False)[["non_resident_enrolment", "non_resident_fte"]].sum(min_count=1)
    grade_profile = add_participation_metrics(grade_profile)
    grade_profile["grade_band"] = grade_profile["grade_band"].str.replace("All ", "", regex=False)
    grade_cols = st.columns(2)
    for column, (_, grade_row) in zip(grade_cols, grade_profile.iterrows()):
        with column:
            st.metric(
                grade_row["grade_band"],
                f"{grade_row['fte_intensity_pct']:.1f}% intensity",
                help=f"{grade_row['non_resident_enrolment']:,.0f} headcount and {grade_row['non_resident_fte']:,.1f} FTE",
            )
    st.caption("These are published grade-band rollups. Elementary and secondary may not fully reconcile to All Grades because adult and ungraded categories can be treated separately.")

    st.divider()
    st.subheader("Value scenario")
    st.info("The estimates below are modelled scenarios—not observed student-status or revenue data. Adjust every assumption to match the district's operating context.")

    assumption_col, result_col = st.columns([1, 1.5])
    with assumption_col:
        st.markdown("##### Assumptions")
        part_time_load = st.slider(
            "Average part-time load (FTE)",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="For example, 0.50 means the average part-time student contributes half of one FTE.",
        )
        full_time_value = st.number_input("Annual value per full-time student ($)", min_value=0, value=18_000, step=500)
        part_time_value = st.number_input("Annual value per part-time student ($)", min_value=0, value=5_000, step=500)
        conversion_rate_pct = st.slider("Part-time students converted to full-time", 0, 50, 10, 5)
        if part_time_value:
            st.caption(f"A full-time student is valued at **{full_time_value / part_time_value:.1f}×** a part-time student in this scenario.")

    status_mix = estimate_status_mix(observed_headcount, observed_fte, part_time_load)
    with result_col:
        st.markdown("##### Scenario results")
        if status_mix is None:
            st.warning("This part-time load assumption cannot reproduce the observed headcount and FTE. Choose a lower part-time load.")
        else:
            value_result = value_scenario(status_mix, full_time_value, part_time_value, conversion_rate_pct / 100)
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Estimated full-time", fmt_number(status_mix["full_time"]))
            r2.metric("Estimated part-time", fmt_number(status_mix["part_time"]))
            r3.metric("Scenario value", fmt_currency(value_result["baseline_value"]))
            r4.metric(f"Value uplift at {conversion_rate_pct}%", fmt_currency(value_result["conversion_uplift"]))

            donut_col, narrative_col = st.columns([1, 1.15])
            with donut_col:
                mix_fig = go.Figure(data=[go.Pie(
                    labels=["Estimated full-time", "Estimated part-time"],
                    values=[status_mix["full_time"], status_mix["part_time"]],
                    hole=.64,
                    marker_colors=["#0b24ab", "#e9c46a"],
                    textinfo="percent",
                )])
                mix_fig.update_layout(showlegend=True, margin=dict(l=0, r=0, t=10, b=10), height=270)
                st.plotly_chart(mix_fig, width="stretch")
            with narrative_col:
                st.markdown(
                    f"""
                    At an average part-time load of **{part_time_load:.2f} FTE**, the observed totals are consistent with approximately **{status_mix['full_time']:,.0f} full-time** and **{status_mix['part_time']:,.0f} part-time** students.

                    Converting **{value_result['converted_students']:,.1f}** modelled part-time students would increase scenario value by **{fmt_currency(value_result['conversion_uplift'])}**, bringing the total to **{fmt_currency(value_result['post_conversion_value'])}**.

                    Scenario value per enrolled student: **{fmt_currency(value_result['value_per_student'])}**.
                    """
                )

    with st.expander("How the scenario is calculated"):
        st.latex(r"Estimated\ part\!\text{-}\!time = \frac{Headcount - FTE}{1 - assumed\ part\!\text{-}\!time\ load}")
        st.latex(r"Estimated\ full\!\text{-}\!time = Headcount - Estimated\ part\!\text{-}\!time")
        st.markdown("Many combinations of full- and part-time students can produce the same aggregate FTE. This model supplies one possible combination based on the chosen average part-time load.")

with compare_tab:
    st.subheader(f"All public school districts · {latest_year}")
    all_period = aggregate_data[aggregate_data["school_year"].between(selected_range[0], selected_range[1])]
    ranking = build_ranking(all_period, metric_col, total_col)
    ranking_display = ranking[["district_label", metric_col, "share_pct", "yoy_pct", "period_change_pct", "provincial_rank"]].copy()
    ranking_display.columns = ["District", measure_label, "Share (%)", "YoY (%)", f"Change since {selected_range[0]} (%)", "Rank"]
    st.dataframe(
        ranking_display.style.format({measure_label: "{:,.1f}" if "FTE" in measure_label else "{:,.0f}", "Share (%)": "{:.2f}", "YoY (%)": "{:+.1f}", f"Change since {selected_range[0]} (%)": "{:+.1f}"}, na_rep="—"),
        width="stretch",
        hide_index=True,
        height=520,
    )

with data_tab:
    st.subheader("Filtered district-year observations")
    table = add_change_metrics(summary, metric_col, total_col)
    visible = table[["school_year", "district_number", "district_name", metric_col, total_col, "share_pct", "yoy_pct"]].copy()
    visible.columns = ["School year", "District", "District name", "Non-resident", "Total", "Share (%)", "YoY (%)"]
    st.dataframe(visible, width="stretch", hide_index=True)
    st.download_button(
        "Download filtered CSV",
        visible.to_csv(index=False).encode("utf-8"),
        file_name=f"bc_non_resident_enrolment_{datetime.now():%Y%m%d}.csv",
        mime="text/csv",
    )

with method_tab:
    st.subheader("Definition and responsible use")
    st.warning("This dashboard measures **non-resident enrolment**, not a directly published international-student field.")
    st.markdown(
        """
        **Derived measures**

        - Non-resident headcount = `TOTAL_ENROLMENT − RESIDENT_ENROLMENT`
        - Non-resident FTE = `TOTAL_FTE − RESIDENT_FTE`
        - Share = non-resident measure ÷ total measure

        **Controls against double-counting**

        The application uses only district-level, public-school, **All Facility Types**, **All Grades** records. It never adds grade-level rows to the corresponding rollup or school-level rows to district totals.

        **Important limitations**

        - A student may have more than one enrolment record if enrolled at multiple schools.
        - Published counts below 10 can be masked as `Msk`; masked values remain missing rather than being treated as zero.
        - Headcount and FTE answer different questions and should not be mixed.
        - FTE intensity is `non-resident FTE ÷ non-resident headcount`; the FTE gap is not a count of part-time students.
        - Full-time/part-time splits and financial values in the Participation & Value tab are assumption-driven scenarios, not Ministry observations.
        - Funding documentation can differ because its FTE rules apply to funding-eligible enrolments.
        - Confirm the non-resident/international equivalence with the Ministry before using these figures for formal financial or policy decisions.
        """
    )
    st.markdown(f"[Official B.C. data catalogue record]({DATA_CATALOGUE_URL}) · [Field definitions]({metadata['definitions_url']})")
    st.caption(f"Dashboard source: {metadata['source_name']} · loaded {metadata['loaded_at']}")

