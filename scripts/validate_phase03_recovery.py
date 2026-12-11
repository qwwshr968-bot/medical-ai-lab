"""Actual synthetic subprocess interruption, corruption and Windows sharing tests."""
import json
import os
import sys
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from medical_ai_lab.core import canonical, write_json
    from medical_ai_lab.partition import PHASE03
    from medical_ai_lab.publication import retry_io
    from medical_ai_lab.resumable import HOME, control, demo, inventory, launch, reserve, transaction, verify_run
    from medical_ai_lab.synthetic_jobs import xgboost_probe

    root = HOME / f"fault-{uuid4().hex}"
    results = {}

    def idle(process):
        if process.wait(timeout=90):
            raise RuntimeError(f"Worker {process.pid} exited with code {process.returncode}; inspect {root}")

    def snapshot(run):
        return inventory(root, run)

    def fault_process(run, fault):
        child = launch(run, root, fault=fault)
        path = root / f"fault-{run}.json"
        deadline = monotonic() + 40
        while not path.exists():
            if child.poll() is not None or monotonic() >= deadline:
                raise RuntimeError(f"No fault marker; inspect {root}")
            sleep(.1)
        signal = json.loads(path.read_bytes())
        process = psutil.Process(signal["pid"])
        family = {child.pid, *(proc.pid for proc in psutil.Process(child.pid).children(recursive=True))}
        if process.pid not in family or process.create_time() != signal["born"] or signal["kind"] != fault:
            raise RuntimeError("Refused to terminate a process outside the synthetic worker")
        return child, process, signal

    config = demo(["xgboost"], batches=False)
    baseline = reserve(config, root)
    idle(launch(baseline, root))
    baseline_tasks, base_attempts = snapshot(baseline)
    assert all(task["state"] == "Completed" for task in baseline_tasks)
    results["A_normal_completion"] = {"completed": len(base_attempts), "manifest_integrity": True}

    interrupted = reserve(config, root, parent=baseline)
    child, process, sig = fault_process(interrupted, "fit")
    # A second engine process cannot claim the same run while the first lease lives.
    idle(launch(interrupted, root))
    running, history = snapshot(interrupted)
    assert [row["state"] for row in running] == ["Completed", "Running", "Pending"]
    assert len(history) == 2
    results["F_duplicate_start"] = {"active_attempts": 1, "history_before_kill": len(history)}
    process.kill()
    child.wait(timeout=30)
    prior, _ = snapshot(interrupted)
    assert [row["state"] for row in prior] == ["Completed", "Interrupted", "Pending"]
    results["B_interrupted_inside_boosting"] = {"killed_owned_pid": sig["pid"], "sequence": sig["sequence"],
                                               "states_after_exit": [row["state"] for row in prior]}
    control(root, interrupted, "resume")
    idle(launch(interrupted, root))
    restored, attempts = snapshot(interrupted)
    assert all(row["state"] == "Completed" for row in restored)
    assert restored[0]["current_attempt"] == prior[0]["current_attempt"] and len(attempts) == 4
    results["G_worker_restart"] = {"new_workers": True, "completed_kept": 1, "total_attempts": len(attempts)}

    def artifact_data(task, history, name):
        attempt = next(row for row in history if row["id"] == task["current_attempt"])
        return root / attempt["artifact"] / name

    diffs = []
    for reference, actual in zip(baseline_tasks, restored, strict=True):
        a = np.load(artifact_data(reference, base_attempts, "probabilities.npy"), allow_pickle=False)
        b = np.load(artifact_data(actual, attempts, "probabilities.npy"), allow_pickle=False)
        diffs.append(float(np.max(np.abs(a - b))))
    assert max(diffs) == 0
    results["J_cv_resume"] = {"fold_max_abs_differences": diffs, "only_incomplete_recomputed": True}

    write_run = reserve(config, root)
    child, process, sig = fault_process(write_run, "write")
    process.kill()
    child.wait(timeout=30)
    old, history = snapshot(write_run)
    assert old[1]["state"] == "Interrupted" and history[1]["artifact"] is None
    complete = artifact_data(old[0], history, "result.json")
    original = complete.read_bytes()
    control(root, write_run, "resume")
    idle(launch(write_run, root))
    assert complete.read_bytes() == original
    results["C_partial_write"] = {"owned_pid": sig["pid"], "partial_not_accepted": True,
                                  "previous_valid_payload_preserved": True}

    corrupted = artifact_data(restored[1], attempts, "probabilities.npy")
    with corrupted.open("ab") as stream:
        stream.write(b"synthetic checkpoint corruption")
    invalid, _ = snapshot(interrupted)
    assert invalid[1]["state"] == "Invalidated"
    control(root, interrupted, "resume")
    idle(launch(interrupted, root))
    repaired, history = snapshot(interrupted)
    assert len(history) == 5 and all(row["state"] == "Completed" for row in repaired)
    assert all(repaired[i]["current_attempt"] == restored[i]["current_attempt"] for i in (0, 2))
    results["D_corruption"] = {"invalidated_only": repaired[1]["id"], "old_attempt_preserved": corrupted.exists()}

    for key, column, mutate in (
        ("E_configuration_drift", "config", lambda item: item | {"threads": 1}),
        ("H_partition_drift", "context", lambda item: item | {"partition_sha256": "0" * 64}),
    ):
        with transaction(root) as db:
            original_column = db.execute(f"SELECT {column} FROM runs WHERE id=?", (baseline,)).fetchone()[0]
            db.execute(f"UPDATE runs SET {column}=? WHERE id=?",
                       (canonical(mutate(json.loads(original_column))).decode(), baseline))
        try:
            verify_run(root, baseline)
        except PermissionError as error:
            results[key] = {"rejected": True, "reason": str(error)}
        else:
            raise AssertionError("Drift accepted")
        finally:
            with transaction(root) as db:
                db.execute(f"UPDATE runs SET {column}=? WHERE id=?", (original_column, baseline))

    paused = reserve(demo(["logistic"], batches=False), root)
    control(root, paused, "pause")
    idle(launch(paused, root))
    assert all(task["state"] == "Pending" for task in snapshot(paused)[0])
    control(root, paused, "resume")
    idle(launch(paused, root))
    assert all(task["state"] == "Completed" for task in snapshot(paused)[0])
    cancelled = reserve(demo(["dummy"], batches=False), root)
    control(root, cancelled, "cancel")
    idle(launch(cancelled, root))
    assert all(task["state"] == "Cancelled" for task in snapshot(cancelled)[0])
    results["user_controls"] = {"pause_resume": True, "cancel": True}

    results["I_windows_sharing_violation"] = windows_probe(root, retry_io)
    results["xgboost_round_probe"] = xgboost_probe()
    full = reserve(demo(), HOME)
    idle(launch(full, HOME))
    tasks, records = inventory(HOME, full)
    assert all(task["state"] == "Completed" for task in tasks)
    results["full_synthetic_run"] = {"run": full, "tasks": len(tasks), "attempts": len(records),
                                     "kinds": sorted({task["kind"] for task in tasks})}
    results["fault_workspace"] = root.relative_to(PHASE03).as_posix()
    write_json(PHASE03 / "CHECKPOINT_VALIDATION.json", results)
    print(json.dumps(results, indent=2, ensure_ascii=True))


def windows_probe(root, retry_io):
    if os.name != "nt":
        return {"executed": False, "reason": "Windows sharing probe requires Windows"}
    import ctypes
    from ctypes import wintypes
    from threading import Event, Thread

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    target, staged = root / "handle-target.txt", root / "handle-staged.txt"
    target.write_bytes(b"prior-valid")
    staged.write_bytes(b"new-complete")
    handle = create(str(target), 0x80000000, 0, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    calls, blocked = 0, Event()

    def publish():
        nonlocal calls
        calls += 1
        try:
            os.replace(staged, target)
        except PermissionError:
            blocked.set()
            raise

    try:
        retry_io(publish, attempts=3, delay=.01)
    except PermissionError as error:
        detail = str(error)
    else:
        close(handle)
        raise AssertionError("Exclusive file handle failed to block replacement")
    close(handle)
    assert target.read_bytes() == b"prior-valid" and staged.read_bytes() == b"new-complete"
    first, calls = calls, 0
    blocked.clear()
    handle = create(str(target), 0x80000000, 0, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    release = Thread(target=lambda: (blocked.wait(3), close(handle)))
    release.start()
    try:
        retry_io(publish)
    finally:
        release.join()
    assert calls >= 2 and target.read_bytes() == b"new-complete"
    return {"executed": True, "bounded_failure_attempts": first, "recovery_attempts": calls,
            "previous_valid_preserved": True, "error": detail}


if __name__ == "__main__":
    main()
