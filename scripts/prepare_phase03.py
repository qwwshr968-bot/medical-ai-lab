"""Create or reverify the Phase 3 split and transformer-only artifacts."""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from medical_ai_lab.clinical_features import ICD_FILE, PREP, SCHEMA_FILE, derive_icd, fit_development, schema
    from medical_ai_lab.cohort import BINARY
    from medical_ai_lab.core import write_json
    from medical_ai_lab.partition import (DECISIONS, PHASE03, SPLIT, build_split, read_development,
                                         read_json, verify_lineage, verify_split)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        lock = verify_split(parent=verify_lineage())
        print(lock["status"], lock["git_source"])
        return
    build_split()
    prep = fit_development()
    PHASE03.mkdir(parents=True, exist_ok=True)
    tables = PHASE03 / "tables"
    figures = PHASE03 / "figures"
    tables.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    for file in ("SPLIT_SUMMARY.json", "CV_SUMMARY.json", "SPLIT_SHA256.json", "SPLIT_LOCK.json"):
        shutil.copyfile(SPLIT / file, PHASE03 / file)
    for file in ("FEATURE_REGISTRY.csv", "ICD_MAPPING_COVERAGE.json"):
        shutil.copyfile(PREP / file, PHASE03 / file)
    for file in (SCHEMA_FILE, ICD_FILE, DECISIONS):
        shutil.copyfile(file, PHASE03 / file.name)
    write_json(PHASE03 / "PREPROCESSING_SUMMARY.json", prep)
    train = read_development("train", "describe")
    rules = schema()
    rows, missing_rows = [], []
    groups = [(str(k), v) for k, v in train.groupby(BINARY)] + [("Overall", train)]
    for field in rules["numeric"] + rules["categorical"]:
        raw = train[field]
        absent = raw.isin(["?", "", "NaN"])
        missing_rows.append({"field": field, "missing": int(absent.sum()), "rate": absent.mean(),
                             "unique_raw": raw.nunique()})
        for outcome, part in groups:
            field_data = part[field]
            if field in rules["numeric"]:
                numeric = pd.to_numeric(field_data, errors="coerce")
                rows.append({"field": field, "outcome": outcome, "denominator": len(part),
                             "n": int(numeric.count()), "missing": int(numeric.isna().sum()),
                             "mean": numeric.mean(), "sd": numeric.std(), "median": numeric.median(),
                             "q1": numeric.quantile(.25), "q3": numeric.quantile(.75)})
            else:
                for level, n in field_data.value_counts().items():
                    rows.append({"field": field, "outcome": outcome, "level": level,
                                 "denominator": len(part), "n": n, "fraction": n / len(part)})
    pd.DataFrame(rows).to_csv(tables / "TRAIN_TABLE_1.csv", index=False, encoding="utf-8-sig")
    miss = pd.DataFrame(missing_rows)
    miss.to_csv(tables / "TRAIN_MISSINGNESS.csv", index=False, encoding="utf-8-sig")
    num = train[rules["numeric"]].apply(pd.to_numeric, errors="coerce")
    a, b = (num.loc[train[BINARY].eq(k)] for k in (0, 1))
    denominator = np.sqrt((a.var() + b.var()) / 2).replace(0, np.nan)
    ((b.mean() - a.mean()) / denominator).rename("descriptive_smd").to_csv(tables / "TRAIN_SMD.csv")
    num.corr(method="spearman").to_csv(tables / "TRAIN_NUMERIC_SPEARMAN.csv")
    derived = derive_icd(train)
    unresolved = []
    for group in derived:
        field = group.removesuffix("_group")
        raw = train.loc[derived[group].eq("Unresolved diagnosis code"), field]
        unresolved.extend({"field": field, "raw_string": code, "training_slots": count}
                          for code, count in raw.value_counts().items())
    pd.DataFrame(unresolved).to_csv(tables / "TRAIN_UNRESOLVED_ICD.csv", index=False)
    stats = read_json(PHASE03 / "SPLIT_SUMMARY.json")
    fig, ax = plt.subplots(figsize=(8, 4.3))
    names = ("Train", "Validation", "Test (sealed)")
    rates = [100 * stats[key]["event_rate"] for key in ("train", "validation", "test")]
    ax.bar(names, rates, color=["#147d83", "#5d95bd", "#7b8791"])
    for index, value in enumerate(rates):
        ax.text(index, value+.2, f"{value:.2f}%", ha="center")
    ax.set_ylim(0, max(rates) * 1.22)
    ax.set_ylabel("Recorded early events per 100 encounters")
    ax.set_title("Partition balance | permitted aggregate counts")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(figures / f"01_partition_balance.{ext}", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.3))
    top = miss.sort_values("rate").tail(10)
    ax.barh(top.field, 100 * top.rate, color="#147d83")
    ax.set_xlabel("Missing markers (%)")
    ax.set_title(f"Training feature completeness | {len(train):,} encounters")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(figures / f"02_training_completeness.{ext}", dpi=160)
    plt.close(fig)
    print(f"Verified frozen split, {len(prep['pipelines'])} transformer pipelines, training-only exploration")


if __name__ == "__main__":
    main()
