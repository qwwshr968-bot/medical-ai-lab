"""Phase 3 views consume only approved aggregates and synthetic engine records."""
import json
from datetime import UTC, datetime

import pandas as pd
import streamlit as st
import yaml

from .clinical_features import PREP, SCHEMA_FILE
from .partition import PHASE03, SPLIT, read_json
from .resumable import HOME, control, demo, inventory, launch, reserve, verify_run
from .uci_ui import read_table


def active():
    return (SPLIT / "SPLIT_LOCK.json").is_file()


def table(name):
    path = PHASE03 / f"{name}.csv"
    return read_table(str(path), path.stat().st_mtime_ns)


def partition_status(t):
    if active():
        st.subheader(t("p3_split"))
        summary = read_json(SPLIT / "SPLIT_SUMMARY.json")
        names = {"train": "Train", "validation": "Validation", "test": t("p3_sealed")}
        st.dataframe([{"partition": names[name], **summary[name]} for name in names], hide_index=True)
        st.caption(t("p3_aggregate"))


def preprocessing(t):
    path = PHASE03 / "PREPROCESSING_SUMMARY.json"
    if not path.is_file():
        return
    prep = read_json(path)
    st.subheader(t("p3_features"))
    st.dataframe(table("FEATURE_REGISTRY"), hide_index=True)
    st.caption(t("p3_transformers"))
    st.dataframe(pd.DataFrame(prep["pipelines"]), hide_index=True)
    st.dataframe(pd.DataFrame(read_json(PHASE03 / "ICD_MAPPING_COVERAGE.json")).fillna(0), hide_index=False)
    with st.expander(t("effective")):
        st.json(yaml.safe_load((PREP / SCHEMA_FILE.name).read_bytes()))
        st.code(f"Feature rules SHA-256: {prep['feature_rules_sha256']}\n"
                f"Split lock SHA-256: {prep['split_lock_sha256']}")


def statistics(t):
    if not (PHASE03 / "tables" / "TRAIN_TABLE_1.csv").is_file():
        return
    st.subheader(t("p3_exploration"))
    tabs = st.tabs(["Table 1", t("missing"), "SMD · Spearman"])
    with tabs[0]:
        st.dataframe(table("tables/TRAIN_TABLE_1"), hide_index=True)
    with tabs[1]:
        st.dataframe(table("tables/TRAIN_MISSINGNESS"), hide_index=True)
    with tabs[2]:
        st.dataframe(table("tables/TRAIN_SMD"), hide_index=True)
        st.dataframe(table("tables/TRAIN_NUMERIC_SPEARMAN"), hide_index=True)


def engine(t, *, diagnostics=False):
    st.subheader(t("p3_engine"))
    st.info(t("p3_synthetic_only"))
    if not diagnostics:
        if st.button(t("p3_launch"), key="p3_launch"):
            try:
                run = reserve(demo())
                launch(run)
                st.success(run)
            except (OSError, ValueError) as error:
                st.error(str(error))
        st.button(t("train_lock"), disabled=True, key="p3_formal_lock")
    runs = inventory()
    if not runs:
        st.caption(t("awaiting"))
        return
    key = "diag" if diagnostics else "manager"
    run = st.selectbox(t("run"), [row["id"] for row in runs], key=f"p3_run_{key}")
    row = next(item for item in runs if item["id"] == run)
    tasks, attempts = inventory(run=run)
    completed = sum(item["state"] == "Completed" for item in tasks)
    states = {item["state"] for item in tasks}
    active_worker = "Running" in states
    if completed == len(tasks):
        status = "Completed"
    elif active_worker:
        status = "Running"
    elif row["control"] != "active":
        status = row["control"].title()
    else:
        status = next((value for value in ("Invalidated", "Interrupted", "Failed") if value in states), "Pending")
    st.progress(completed / len(tasks), text=f"{completed}/{len(tasks)} · {status}")
    if not diagnostics:
        c1, c2, c3, c4 = st.columns(4)
        try:
            verify_run(HOME, run)
            eligible = not active_worker and row["control"] != "cancelled" and completed < len(tasks)
        except (OSError, PermissionError, ValueError):
            eligible = False
        for col, operation, disabled in ((c1, "pause", row["control"] != "active" or completed == len(tasks)),
                                         (c2, "resume", not eligible),
                                         (c3, "cancel", row["control"] == "cancelled" or completed == len(tasks))):
            if col.button(t(f"p3_{operation}"), disabled=disabled, key=f"p3_{operation}"):
                try:
                    control(HOME, run, operation)
                    if operation == "resume":
                        launch(run)
                    st.rerun()
                except (OSError, PermissionError, ValueError) as error:
                    st.error(str(error))
        c4.button(t("refresh"), key="p3_refresh_engine")
        st.caption(t("p3_resume") + f" · {eligible}")
    else:
        st.code(str(HOME / "engine.sqlite3"))
    st.dataframe(tasks, hide_index=True)
    processed = [item | {"heartbeat": datetime.fromtimestamp(item["heartbeat"], UTC).isoformat()}
                 for item in attempts]
    st.dataframe(processed, hide_index=True)
    with st.expander(t("effective")):
        st.json({"config": json.loads(row["config"]), "config_hash": row["config_hash"],
                 "context": json.loads(row["context"])})
