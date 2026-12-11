"""Publication-ready aggregate figures. The inputs contain no patient identifiers."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

from .uci_audit import PHASE01, SCOPE
from .uci_schema import AGES, DRUGS, LABS, OUTCOMES

TEAL = "#147d83"
NAVY = "#163447"
GRAY = "#607782"
PALETTE = [TEAL, "#5d95bd", "#c38349", "#855f93"]


def render_figures(output=PHASE01):
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    def table(name):
        return pd.read_csv(output / "tables" / f"{name}.csv", keep_default_na=False)

    def save(figure, order, filename, title, subtitle):
        figure.suptitle(title, x=0.03, y=0.985, ha="left", color=NAVY, fontsize=17, weight="bold")
        figure.text(0.03, 0.925, subtitle, fontsize=9, color=GRAY)
        figure.text(0.03, 0.016, f"{SCOPE} | UCI Diabetes 130-US Hospitals", fontsize=8, color=GRAY)
        try:
            figure.tight_layout(rect=(0.02, 0.045, 0.99, 0.88))
            for extension in ("png", "svg"):
                figure.savefig(figures / f"{order:02d}_{filename}.{extension}", dpi=170,
                               facecolor="white")
        finally:
            plt.close(figure)

    def bars(order, filename, title, series, unit, subtitle, *, percent=False):
        height = max(4.1, min(12, len(series) * 0.28 + 2.5))
        fig, axis = plt.subplots(figsize=(9.8, height))
        axis.barh(series.index.astype(str), series.to_numpy(), color=TEAL, zorder=3)
        axis.invert_yaxis()
        axis.set_xlabel(unit)
        axis.xaxis.set_major_formatter(PercentFormatter(100) if percent else FuncFormatter(
            lambda value, _: f"{value:,.0f}"))
        axis.grid(axis="x", alpha=0.2, zorder=0)
        axis.spines[["top", "right", "left"]].set_visible(False)
        save(fig, order, filename, title, subtitle)

    freq = table("field_frequencies")

    def counts(field):
        return freq[freq.field.eq(field)].set_index("value")["count"]

    schema = table("schema_by_group").set_index("group").fields
    encounters = int(counts("age").sum())
    sample = f"{encounters:,} full-source encounters"
    bars(1, "source_structure", "Raw fields by research domain", schema, "Fields",
         f"{schema.sum()} source fields | {sample}")
    patient = table("patient_frequency")
    fig, axis = plt.subplots(figsize=(9.8, 4.8))
    axis.bar(patient.encounters_per_patient, patient.patients, color=TEAL)
    axis.set_yscale("log")
    axis.set_xlabel("Recorded encounters per patient")
    axis.set_ylabel("Patients (log scale)")
    axis.grid(axis="y", alpha=0.2)
    save(fig, 2, "patient_encounters", "Recorded encounters per patient",
         f"{patient.patients.sum():,} distinct patient identifiers | {sample}")
    bars(3, "age_groups", "Recorded age groups", counts("age").reindex(AGES, fill_value=0),
         "Encounters", sample)
    bars(4, "gender", "Recorded gender categories", counts("gender"), "Encounters", sample)
    bars(5, "readmission", "Recorded inpatient readmission categories",
         counts("readmitted").reindex(OUTCOMES, fill_value=0), "Encounters",
         f"{sample} | Raw labels, no time-to-event inference")
    absent = table("missingness").set_index("field").missing_percentage
    bars(6, "missingness", "Lexical missingness by field", absent[absent.gt(0)].sort_values(ascending=False),
         "Encounters with missing markers (%)", f"{sample} | Laboratory None excluded", percent=True)
    stay = counts("time_in_hospital")
    stay.index = stay.index.astype(int)
    bars(7, "length_of_stay", "Observed inpatient stay duration", stay.sort_index(), "Encounters",
         f"{sample} | Days between admission and discharge")
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 4.3), sharey=True)
    for axis, field in zip(axes, ("number_outpatient", "number_emergency", "number_inpatient"), strict=True):
        distribution = counts(field)
        axis.bar(distribution.index.astype(int), distribution, color=TEAL)
        axis.set_yscale("log")
        axis.set_title(field.removeprefix("number_").capitalize())
        axis.set_xlabel("Recorded visits")
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Encounters (log scale)")
    save(fig, 8, "prior_utilization", "Healthcare utilization in the preceding year",
         f"{sample} | Three distinct visit types")
    icd = table("icd_groups")
    bars(9, "primary_icd_group", "Primary diagnosis by draft ICD-9 category",
         icd[icd.field.eq("diag_1")].set_index("category")["count"].sort_values(ascending=False),
         "Encounters", f"{sample} | String-based descriptive grouping")
    disposition = table("discharge_groups").set_index("candidate_category")["records"]
    bars(10, "discharge", "Discharge disposition groups from official mappings", disposition,
         "Encounters", f"{sample} | Candidate clinical groupings")
    labs = pd.concat([counts(field).rename(field) for field in LABS], axis=1).fillna(0).T
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for axis, field in zip(axes, LABS, strict=True):
        states = labs.loc[field][labs.loc[field].gt(0)].reindex(["None", "Norm", ">7", ">8", ">200", ">300"]).dropna()
        axis.bar(states.index, states, color=[GRAY if value == "None" else TEAL for value in states.index])
        axis.set_title(field)
        axis.set_ylabel("Encounters")
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    save(fig, 11, "lab_states", "HbA1c and serum glucose test states",
         f"{sample} | None indicates unmeasured")
    med = freq[freq.field.isin(DRUGS)].pivot(index="field", columns="value", values="count").fillna(0)
    med = med.reindex(columns=["Steady", "Up", "Down"], fill_value=0)
    med = med.assign(total=med.sum(axis=1)).sort_values("total", ascending=False).drop(columns="total")
    fig, (axis, labels) = plt.subplots(1, 2, figsize=(12.2, 8.5), gridspec_kw={"width_ratios": [3, 1]})
    med.plot.barh(stacked=True, ax=axis, color=PALETTE[:3], width=0.72)
    axis.invert_yaxis()
    axis.set_xlabel("Encounters by documented state (No omitted from bars)")
    axis.set_ylabel("")
    changes = pd.concat([counts("change").rename(index={"Ch": "Change", "No": "No change"}),
                         counts("diabetesMed").rename(index={"Yes": "Diabetes med", "No": "No diabetes med"})])
    labels.barh(changes.index, changes, color=TEAL)
    labels.invert_yaxis()
    labels.set_xlabel("Encounters")
    save(fig, 12, "medication", "Diabetes medications and treatment changes",
         f"{sample} | In-encounter documentation")
    both = table("missingness_cooccurrence").set_index("field")
    fig, axis = plt.subplots(figsize=(10, 7.8))
    matrix = axis.imshow(both.to_numpy() * 100, cmap="GnBu", vmin=0, vmax=100)
    axis.set_xticks(np.arange(len(both.columns)), both.columns, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(both.index)), both.index)
    fig.colorbar(matrix, ax=axis, label="Encounters jointly missing (%)")
    for row, values in enumerate(both.to_numpy()):
        for col, value in enumerate(values):
            axis.text(col, row, f"{value:.1%}", ha="center", va="center",
                      fontsize=8, color="white" if value > 0.55 else NAVY)
    save(fig, 13, "missingness_heatmap", "Co-occurrence of missing markers",
         f"{sample} | Diagonal shows marginal percentages; unmeasured laboratory states excluded")
