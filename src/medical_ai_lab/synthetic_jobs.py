"""Synthetic-only execution of resumable folds and deterministic batches."""
import json
import os
from threading import Event, Thread
from time import sleep

import joblib
import numpy as np
import psutil
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from .core import LABEL, default_config, digest, write_json
from .data import FEATURES, GROUP, TARGET, generate, split
from .evaluation import cluster_draws
from .models import fit, probabilities
from .publication import fingerprints, stage_directory
from .resumable import HOME, claim, finish, location, pulse, reconcile, relative_artifact, verify_run


def signal(root, task, kind):
    record = {"pid": os.getpid(), "born": psutil.Process().create_time(), "task": task["id"],
              "sequence": task["sequence"], "kind": kind}
    path = root / f"fault-{task['run']}.json"
    temp = path.with_suffix(".tmp")
    write_json(temp, record)
    temp.replace(path)
    sleep(20)


def execute(root, run_id, fault=None):
    root = location(root)
    if not root.is_relative_to(HOME.resolve()):
        raise PermissionError("Synthetic worker cannot access formal storage")
    _, config = verify_run(root, run_id)
    reconcile(root, run_id)
    params = default_config().model_copy(update={"seed": config["seed"], "records": 1200,
                                                 "cpu_threads": config["threads"]})
    fixture = generate(params)
    cv = list(StratifiedGroupKFold(n_splits=config["folds"], shuffle=True, random_state=config["seed"])
              .split(fixture, fixture[TARGET], fixture[GROUP]))
    with threadpool_limits(limits=config["threads"]):
        while leased := claim(root, run_id):
            task, attempt = leased
            stopped = Event()

            def heartbeat():
                while not stopped.wait(1):
                    pulse(root, attempt)

            thread = Thread(target=heartbeat, daemon=True)
            thread.start()
            try:
                path = root / relative_artifact(task, attempt)
                with stage_directory(path) as stage:
                    if fault == "write" and task["sequence"] == 1:
                        with (stage / "result.json").open("wb") as part:
                            part.write(b'{"partial":')
                            part.flush()
                            os.fsync(part.fileno())
                            signal(root, task, "write")
                    result = compute(task, fixture, cv, params, stage,
                                     trip=lambda: signal(root, task, "fit") if (
                                         fault == "fit" and task["sequence"] == 1) else None)
                    write_json(stage / "result.json", {"label": LABEL, **result})
                    write_json(stage / "COMPLETE.json", {
                        "run": task["run"], "task": task["id"], "attempt": attempt, "label": LABEL,
                        "config_sha256": task["config_hash"],
                        "identity_sha256": digest(task["context"].encode()),
                        "files": fingerprints(stage),
                    })
                finish(root, task, attempt)
            except Exception as error:
                finish(root, task, attempt, f"{type(error).__name__}: {error}")
                raise
            finally:
                stopped.set()
                thread.join()


def compute(task, frame, cv, config, stage, *, trip):
    if task["kind"] == "fold":
        train_i, val_i = cv[task["fold"] - 1]
        train, val = frame.iloc[train_i], frame.iloc[val_i]
        model_name = task["trial"]
        if model_name == "xgboost":
            prediction = fit_xgboost(train, val, config, stage, trip)
        else:
            model = fit({"random_forest": "forest"}.get(model_name, model_name), config, train)
            prediction = probabilities(model, val)
            joblib.dump(model, stage / "model.joblib")
        np.save(stage / "probabilities.npy", prediction, allow_pickle=False)
        return {"trial": model_name, "fold": task["fold"], "predictions": len(prediction)}
    batch = task["batch"]
    train, held = split(frame, config)
    if task["kind"] == "bootstrap":
        rng_seed = config.seed + batch
        draws = list(cluster_draws(held[GROUP], seed=rng_seed, replicates=8))
        rates = [float(held.iloc[idx][TARGET].mean()) for idx in draws]
        return {"batch": batch, "seed": rng_seed, "draw_ids": list(range(batch * 8, batch * 8 + 8)),
                "rates": rates, "valid": sum(0 < rate < 1 for rate in rates),
                "invalid": sum(rate in (0, 1) for rate in rates)}
    import shap

    pipeline = fit("forest", config, train)
    matrix = pipeline.named_steps["pre"].transform(held[list(FEATURES)])
    start = batch * 8
    explainer = shap.TreeExplainer(pipeline.named_steps["estimator"])
    values = explainer(matrix[start:start + 8])
    scores = values.values[:, :, 1]
    expected = pipeline.predict_proba(held.iloc[start:start + 8][list(FEATURES)])[:, 1]
    np.testing.assert_allclose(scores.sum(axis=1) + values.base_values[:, 1], expected, atol=1e-6)
    np.save(stage / "shap.npy", scores, allow_pickle=False)
    return {"batch": batch, "output_space": "probability", "seeds": [config.seed],
            "sample_indices": held.index[start:start + 8].tolist(),
            "background": "TreeExplainer tree_path_dependent training path counts"}


def fit_xgboost(train, valid, config, stage, trip):
    import xgboost as xgb

    from .models import preprocessor

    class FaultCallback(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            if epoch == 0:
                trip()
            return False

    pre = preprocessor()
    x = pre.fit_transform(train[list(FEATURES)])
    v = pre.transform(valid[list(FEATURES)])
    params = {"objective": "binary:logistic", "tree_method": "hist", "device": "cpu",
              "seed": config.seed, "nthread": config.cpu_threads, "max_depth": 3}
    train_matrix = xgb.DMatrix(x, label=train[TARGET], nthread=config.cpu_threads)
    model = xgb.train(params, train_matrix, num_boost_round=8, callbacks=[FaultCallback()])
    joblib.dump(pre, stage / "preprocessor.joblib")
    model.save_model(stage / "model.ubj")
    return model.predict(xgb.DMatrix(v, nthread=config.cpu_threads))


def xgboost_probe():
    """Compare continuation under two synthetic settings; keep fold-level recovery authoritative."""
    import xgboost as xgb

    rng = np.random.default_rng(42)
    x = rng.normal(size=(320, 5))
    d = xgb.DMatrix(x, label=(x[:, 0] + x[:, 2] > 0.5).astype(int), nthread=2)
    result = {}
    for label, rate in (("deterministic_hist", 1.0), ("row_subsampling", .7)):
        params = {"objective": "binary:logistic", "seed": 42, "nthread": 2,
                  "tree_method": "hist", "subsample": rate, "max_depth": 3}
        baseline = xgb.train(params, d, num_boost_round=12)
        prefix = xgb.train(params, d, num_boost_round=5)
        restored = xgb.Booster()
        restored.load_model(prefix.save_raw())
        continued = xgb.train(params, d, num_boost_round=7, xgb_model=restored)
        result[label] = {"completed_before": 5, "after": continued.num_boosted_rounds(),
                         "max_abs_prediction_difference": float(np.abs(baseline.predict(d) - continued.predict(d)).max()),
                         "actual_device": json.loads(continued.save_config())["learner"]["generic_param"]["device"]}
    return result
