"""Synthetic-only XGBoost input and device checks."""
import json
import subprocess
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import xgboost as xgb
from scipy import sparse
from threadpoolctl import threadpool_limits


def gpu_status():
    try:
        data = subprocess.check_output(["nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        name, driver, total, used, utilization = (part.strip() for part in data.splitlines()[0].split(","))
        return {"name": name, "driver": driver, "total_mib": int(total), "used_mib": int(used),
                "utilization_percent": int(utilization)}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def actual_device(booster):
    return json.loads(booster.save_config())["learner"]["generic_param"]["device"]


def zero_semantics():
    raw = np.tile(np.asarray([[0.], [1.], [np.nan]], np.float32), (20, 1))
    y = np.tile([0, 1, 1], 20)
    implicit = sparse.csr_matrix(raw)
    explicit = sparse.csr_matrix((raw.ravel(), np.zeros(len(raw), dtype=np.int32),
                                   np.arange(len(raw)+1, dtype=np.int32)), shape=raw.shape)
    matrices = {key: xgb.DMatrix(matrix, label=y, missing=np.nan, nthread=2)
                for key, matrix in (("dense", raw), ("implicit", implicit), ("explicit", explicit))}
    sizes = {key: int(matrix.num_nonmissing()) for key, matrix in matrices.items()}
    booster = xgb.train({"objective": "binary:logistic", "tree_method": "hist", "nthread": 2,
                         "max_depth": 2}, matrices["dense"], num_boost_round=10)
    dense, other, stored = (booster.predict(matrices[key]) for key in ("dense", "implicit", "explicit"))
    if sizes != {"dense": 40, "implicit": 20, "explicit": 40} or not np.array_equal(dense, stored) or np.array_equal(dense, other):
        raise ValueError("Dense/CSR/NaN semantics differ from expected behavior")
    return {"nonmissing": sizes, "true_nan_per_input": 20, "clinical_zero_per_input": 20,
            "dense_explicit_max_probability_difference": float(np.abs(dense-stored).max()),
            "dense_implicit_max_probability_difference": float(np.abs(dense-other).max())}


def probe():
    rng = np.random.default_rng(42)
    n, width = 51000, 173
    x = np.zeros((n, width), np.float32)
    x[:, :8] = rng.poisson(2.5, (n, 8))
    for column in range(8, 170, 9):
        x[np.arange(n), column + rng.integers(0, 9, n)] = 1
    y = (rng.uniform(0, 1, n) < (0.07 + .02*x[:, 0])).astype(np.int8)
    results = {}
    with threadpool_limits(1, user_api="blas"), TemporaryDirectory() as folder:
        for device in ("cpu", "cuda"):
            times = []
            try:
                with warnings.catch_warnings(record=True) as observed:
                    for _ in range(2):
                        start = perf_counter()
                        model = xgb.XGBClassifier(n_estimators=200, max_depth=4, n_jobs=6,
                            tree_method="hist", objective="binary:logistic", device=device, random_state=42)
                        model.fit(x[:40000], y[:40000])
                        times.append(perf_counter()-start)
                    booster = model.get_booster()
                    actual = actual_device(booster)
                    if not actual.startswith(device):
                        raise ValueError(f"Unexpected runtime device {actual}")
                    matrix = xgb.DMatrix(x[40000:], missing=np.nan, nthread=6)
                    p = booster.predict(matrix)
                    status = gpu_status() if device == "cuda" else None
                    path = Path(folder) / (device + ".ubj")
                    booster.save_model(path)
                    copy = xgb.Booster()
                    copy.load_model(path)
                    copy.set_param({"device": device, "nthread": 6})
                    delta = float(np.abs(copy.predict(matrix)-p).max())
                    if delta or not np.isfinite(p).all():
                        raise ValueError("Device or predictions differ after reload")
                results[device] = {"actual": actual, "fit_seconds": times, "median": float(np.median(times)),
                                   "reload_max_abs_difference": delta, "gpu_status": status,
                                   "warnings": [str(w.message) for w in observed]}
            except (RuntimeError, OSError, ValueError, xgb.core.XGBoostError) as exc:
                results[device] = {"error": str(exc), "fit_seconds": times}
    cpu, cuda = results["cpu"], results["cuda"]
    if "error" in cpu:
        raise ValueError(cpu["error"])
    gpu = cuda.get("gpu_status")
    use_cuda = gpu and cuda["median"] <= .9*cpu["median"] and gpu["used_mib"] < .9*gpu["total_mib"]
    return {"synthetic_only": True, "xgb_version": xgb.__version__, "build": xgb.build_info(),
            "device_results": results, "selected": "cuda" if use_cuda else "cpu",
            "matrix_shape": [n, width], "matrix_bytes": x.nbytes, "zero_semantics": zero_semantics(),
            "driver_check": gpu_status()}
