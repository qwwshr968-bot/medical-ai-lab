"""Aggregate-only research figures for the approved cohort definition."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import StrMethodFormatter

from .uci_figures import GRAY, NAVY, PALETTE, TEAL

DISPLAY = {
    "invalid_key": "Invalid identifier", "age_ineligible": "Age below 20 or invalid",
    "death_related": "Death-related disposition", "hospice": "Hospice disposition",
    "acute_transfer": "Acute hospital transfer", "unknown_disposition": "Unknown or unusable disposition",
    "disposition_review": "Disposition adjudication", "invalid_outcome": "Invalid source outcome",
}


def render(summary, tables, output, scope):
    directory = output / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    n = summary["records"]

    def finish(figure, index, slug, title, subtitle=None):
        figure.suptitle(title, x=0.03, y=0.98, ha="left", fontsize=17, weight="bold", color=NAVY)
        figure.text(0.03, 0.92, subtitle or f"{n:,} eligible encounters", fontsize=10, color=GRAY)
        figure.text(0.03, 0.016, f"{scope} | Baseline 001 | Overall descriptive analysis", fontsize=8, color=GRAY)
        try:
            figure.tight_layout(rect=(0.02, 0.05, 0.98, 0.87))
            for extension in ("png", "svg"):
                figure.savefig(directory / f"{index:02d}_{slug}.{extension}", dpi=165, facecolor="white")
        finally:
            plt.close(figure)

    def horizontal(ax, series, unit="Encounters"):
        ax.barh(series.index.astype(str), series, color=TEAL)
        ax.invert_yaxis()
        ax.set_xlabel(unit)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    def bars(index, name, title, series, unit="Encounters", note=None):
        figure, axis = plt.subplots(figsize=(9.5, max(4.4, len(series) * 0.30 + 2)))
        horizontal(axis, series, unit)
        finish(figure, index, name, title, note)

    frequency = tables["frequency"]

    def counts(name, *, numeric=False):
        values = frequency[frequency.field.eq(name)].set_index("value").records.copy()
        if numeric:
            values.index = pd.to_numeric(values.index, errors="coerce")
            values = values[values.index.notna()]
            values = values.sort_index()
        return values

    flow = tables["COHORT_FLOW_COUNTS"]
    items = [(f"Official source       {summary['source_records']:,} encounters", None)]
    items.extend((f"{DISPLAY[row.step]}       −{row.sequential_excluded_records:,}    |    "
                  f"{row.remaining_records:,} remaining", GRAY) for row in flow.itertuples(index=False))
    items.append((f"{scope}       {n:,} encounters", None))
    figure, axis = plt.subplots(figsize=(9.5, 8.2))
    axis.set_axis_off()
    for index, (label, color) in enumerate(items):
        y = 0.96 - index * 0.103
        axis.text(0.5, y, label, ha="center", va="center", fontsize=10.5,
                  color=color or NAVY, weight="bold" if not color else "normal",
                  bbox={"boxstyle": "round,pad=.55", "edgecolor": "#b3d1d3", "facecolor": "#f0f8f9"})
        if index < len(items) - 1:
            axis.annotate("", (0.5, y - 0.068), (0.5, y - 0.04),
                          arrowprops={"arrowstyle": "->", "color": GRAY})
    finish(figure, 1, "cohort_flow", "Study Cohort Flow Diagram",
           "Sequential exclusions | Every source encounter counted once")
    figure, axis = plt.subplots(figsize=(9.5, 4.9))
    compare = pd.DataFrame({"Official source": [summary["source_records"], summary["source_patients"]],
                            scope: [n, summary["patients"]["unique_patients"]]},
                           index=["Encounters", "Patients"])
    compare.plot.bar(ax=axis, color=PALETTE[:2], rot=0)
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.set_ylabel("Count (unit shown on x-axis)")
    finish(figure, 2, "encounters_patients", "Encounter and Patient Counts")
    distribution = tables["patient_encounter_frequency"]
    figure, axis = plt.subplots(figsize=(9.5, 4.9))
    axis.bar(distribution.encounters_per_patient, distribution.patients, color=TEAL)
    axis.set_yscale("log")
    axis.set_xlabel("Eligible encounters per patient")
    axis.set_ylabel("Patients (log scale)")
    finish(figure, 3, "repeats", "Repeated Hospitalization Distribution",
           f"{summary['patients']['unique_patients']:,} unique patient identifiers")
    outcome = summary["outcome"]
    bars(4, "outcome", "Outcome Distribution",
         pd.Series({"Recorded early (<30)": outcome["positive"], "Other legal labels": outcome["negative"]}),
         note=f"{n:,} encounters | Early label: {outcome['positive_fraction_full_source']:.2%}")
    bars(5, "ages", "Age Group Distribution", counts("age").sort_index())
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.9))
    for axis, field in zip(axes, ("gender", "race"), strict=True):
        horizontal(axis, counts(field))
        axis.set_title(field.title())
    finish(figure, 6, "demographics", "Sex and Demographic Distribution")
    bars(7, "stay", "Length of Stay Distribution", counts("time_in_hospital", numeric=True), note=f"{n:,} encounters | Stay in days")
    figure, axes = plt.subplots(1, 3, figsize=(11, 4.9), sharey=True)
    for axis, field in zip(axes, ("number_inpatient", "number_emergency", "number_outpatient"), strict=True):
        series = counts(field, numeric=True)
        axis.bar(series.index, series, color=TEAL)
        axis.set_yscale("log")
        axis.set_title(field.removeprefix("number_").title())
        axis.set_xlabel("Visits")
    axes[0].set_ylabel("Encounters (log scale)")
    finish(figure, 8, "prior_use", "Prior Healthcare Utilization", f"{n:,} encounters | Recorded preceding-year counts")
    labs = tables["lab_states"].pivot(index="field", columns="state", values="records")
    figure, axis = plt.subplots(figsize=(9.5, 4.8))
    labs[["Unmeasured", "Measured normal", "Measured abnormal", "Unresolved"]].plot.barh(
        stacked=True, ax=axis, color=PALETTE)
    axis.set_xlabel("Encounters")
    axis.set_ylabel("")
    axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    finish(figure, 9, "lab_status", "Laboratory Measurement Status")
    missing = tables["missingness_comparison"].set_index("field")
    focus = missing.loc[missing.focus, ["source_missing_percentage", "cohort_missing_percentage"]]
    figure, axis = plt.subplots(figsize=(9.5, 5.6))
    focus.rename(columns={"source_missing_percentage": "Source", "cohort_missing_percentage": scope}).plot.barh(
        ax=axis, color=PALETTE[:2])
    axis.invert_yaxis()
    axis.set_xlabel("Lexical missingness (%)")
    axis.set_ylabel("")
    finish(figure, 10, "missing", "Missing Data Overview", "Denominators are each dataset's encounter count | Lab None reported separately")
    diagnoses = tables["diagnosis_groups"]
    bars(11, "diagnoses", "Clinical Diagnosis Distribution",
         diagnoses[diagnoses.field.eq("diag_1")].set_index("candidate_group").records.sort_values(ascending=False),
         note=f"{n:,} primary diagnosis slots | Candidate ranges, unresolved codes retained")
    categories = tables["TABLE_1_OVERALL"]
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 6.8))
    for axis, field in zip(axes, ("admission_type_id", "discharge_disposition_id"), strict=True):
        subset = categories[categories.field.eq(field)].sort_values("n", ascending=False)
        horizontal(axis, subset.set_index("category").n)
        axis.set_title(field.replace("_id", "").replace("_", " ").title())
        axis.set_ylabel("Official code")
    finish(figure, 12, "administrative_categories", "Admission and Discharge Categories",
           f"{n:,} encounters | Refer to official mapping and Table 1 for code meanings")
    figure, axes = plt.subplots(1, 3, figsize=(11.5, 4.9))
    for axis, field in zip(axes, ("insulin", "diabetesMed", "change"), strict=True):
        horizontal(axis, counts(field))
        axis.set_title(field)
    finish(figure, 13, "treatment", "Medication and Treatment Patterns",
           f"{n:,} encounters | Within-encounter record status")
