"""Immutable per-run requests and a local SQLite registry."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import psutil

from .core import LABEL, ROOT, RUNS, SmokeConfig, authorize, canonical, digest, git_commit


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def database(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(root / "registry.sqlite3", timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, label TEXT NOT NULL, status TEXT NOT NULL,
                    approved_at TEXT NOT NULL, started_at TEXT, ended_at TEXT,
                    git_commit TEXT NOT NULL, config TEXT NOT NULL, config_sha256 TEXT NOT NULL,
                    pid INTEGER, error TEXT
                )
            """)
            yield connection
    finally:
        connection.close()


def reserve(config: SmokeConfig, root: Path = RUNS) -> str:
    authorize(scope=config.scope, operation="fit")
    run_id = uuid4().hex
    directory = root / run_id
    directory.mkdir(parents=True, exist_ok=False)
    payload = canonical(config.model_dump(mode="json"))
    (directory / "request.json").write_bytes(payload)
    with database(root) as db:
        db.execute("""INSERT INTO runs
            (id,label,status,approved_at,git_commit,config,config_sha256)
            VALUES (?,?,?,?,?,?,?)""",
            (run_id, LABEL, "queued", now(), git_commit(), payload.decode(), digest(payload)))
    return run_id


def list_runs(root: Path = RUNS) -> list[dict]:
    with database(root) as db:
        rows = [dict(row) for row in db.execute("SELECT * FROM runs ORDER BY approved_at DESC, rowid DESC")]
        for item in rows:
            if item["status"] not in {"queued", "running"} or not item["pid"]:
                continue
            if not psutil.pid_exists(item["pid"]):
                message = "Worker exited before recording a terminal status"
                cursor = db.execute("""UPDATE runs SET status='failed', ended_at=?, error=?
                    WHERE id=? AND status IN ('queued','running')""", (now(), message, item["id"]))
                if cursor.rowcount:
                    item.update(status="failed", error=message)
                else:
                    item.update(dict(db.execute("SELECT * FROM runs WHERE id=?", (item["id"],)).fetchone()))
        return rows


def claim(run_id: str, root: Path = RUNS) -> tuple[Path, SmokeConfig, dict]:
    if not re.fullmatch("[0-9a-f]{32}", run_id):
        raise ValueError("Invalid run identifier")
    with database(root) as db:
        row = db.execute("SELECT * FROM runs WHERE id=? AND status='queued'", (run_id,)).fetchone()
        if row is None:
            raise ValueError("Run must be registered and queued")
        changed = db.execute("""UPDATE runs SET status='running', started_at=?, pid=?
            WHERE id=? AND status='queued'""", (now(), os.getpid(), run_id)).rowcount
        if not changed:
            raise ValueError("Run already claimed")
    directory = root / run_id
    return directory, validate_request(directory, dict(row)), dict(row)


def validate_request(directory: Path, row: dict) -> SmokeConfig:
    payload = (directory / "request.json").read_bytes()
    if digest(payload) != row["config_sha256"] or payload.decode() != row["config"]:
        raise ValueError("Approved and on-disk configurations differ")
    config = SmokeConfig.model_validate(json.loads(payload))
    if canonical(config.model_dump(mode="json")) != payload:
        raise ValueError("Worker configuration differs from approved configuration")
    authorize(scope=config.scope, operation="fit")
    return config


def finish(run_id: str, *, error: str | None = None, root: Path = RUNS,
           status_from: str = "running") -> None:
    with database(root) as db:
        db.execute("""UPDATE runs SET status=?, ended_at=?, error=? WHERE id=? AND status=?
            AND (?='queued' OR pid=?)""",
            ("failed" if error else "passed", now(), error, run_id, status_from,
             status_from, os.getpid()))


def launch(config: SmokeConfig) -> str:
    run_id = reserve(config)
    directory = RUNS / run_id
    env = os.environ.copy()
    env.update({key: str(config.cpu_threads) for key in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
    env["PYTHONIOENCODING"] = "utf-8"
    options = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS} if (
        os.name == "nt") else {"start_new_session": True}
    try:
        with (directory / "worker.log").open("xb") as log:
            process = subprocess.Popen(
                [sys.executable, str(ROOT / "scripts" / "smoke_test.py"), "--run-id", run_id],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, **options,
            )
        with database(RUNS) as db:
            db.execute("UPDATE runs SET pid=? WHERE id=? AND status='queued'",
                       (process.pid, run_id))
    except OSError as error:
        finish(run_id, error=str(error), status_from="queued")
        raise
    return run_id
