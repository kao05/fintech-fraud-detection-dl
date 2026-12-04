"""Etapa 4, Acción 3: reajuste de baselines y predicciones en dev de los modelos congelados.

Solo usa train y dev. Este módulo NO carga el test.
"""
from __future__ import annotations

import hashlib
import json

import joblib

from src.data import ROOT
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import pr_auc, roc_auc
from src.evaluate_final import brier, metrics_at_threshold

BASELINES = ("logreg", "xgboost")




def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(rel_path):
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- redes
def nn_run_specs(cfg) -> list[dict]:
    """Las 24 corridas de red (arquitectura x estrategia x semilla), leídas de nn_final_configs.json."""
    nn = read_json(cfg["paths"].get("nn_final_configs", "reports/nn_final_configs.json"))
    specs = []
    for kind, by_strategy in nn.items():
        for strategy, c in by_strategy.items():
            for s in c["seeds"]:
                specs.append({
                    "key": f"{kind}|{strategy}|{s}",
                    "model": kind, "strategy": strategy, "variant": c["variant"], "seed": int(s),
                    "arch": c["arch"],
                    "weights": c["weights_pattern"].replace("<seed>", str(s)),
                    "dev_preds": c["dev_preds_pattern"].replace("<seed>", str(s)),
                    "pr_auc_ref": float(c["pr_auc_per_seed"][str(s)]),
                })
    return specs


def predict_nn(spec, cfg, X, idx, vocab):
    """Construye la arquitectura, carga los pesos guardados y predice."""
    import keras
    from src.models import build_model
    from src.train import make_inputs

    keras.backend.clear_session()
    model = build_model(spec["model"], cfg, X.shape[1], vocab, **spec["arch"])
    model.load_weights(ROOT / spec["weights"])
    kind_in = "mlp_embeddings" if spec["model"] == "mlp_embeddings" else "mlp"
    x = make_inputs(X, idx[list(vocab)], kind_in, list(vocab))
    return model.predict(x, batch_size=8192, verbose=0).ravel()


# ---------------------------------------------------------------- baselines
def refit_baselines(cfg, X_tr, y_tr) -> dict:
    """Logística (C=0.1) y XGBoost x 3 semillas, SOLO con train. Se guardan en models/baselines/.
    Si el archivo ya existe se reutiliza (la celda se puede relanzar sin reentrenar)."""
    from src.baselines import fit_logreg, fit_xgboost

    xgb_final = read_json(cfg["xgb_search"]["final_config_file"])
    d = ROOT / cfg["paths"]["baselines_dir"]
    d.mkdir(parents=True, exist_ok=True)
    out = {}

    f = d / "logreg.joblib"
    if f.exists():
        model, secs = joblib.load(f), None
    else:
        model, secs = fit_logreg(X_tr, y_tr, cfg)
        joblib.dump(model, f)
    out["logreg|class_weight|-"] = {"model": "logreg", "strategy": "class_weight", "seed": None,
                                    "variant": f"C={model.C}", "file": f, "obj": model, "train_time_s": secs}

    for s in cfg["seeds"]:
        f = d / f"xgboost_s{s}.joblib"
        n = int(xgb_final["per_seed"][str(s)]["refit_n_estimators"])
        if f.exists():
            model, secs = joblib.load(f), None
        else:
            model, secs = fit_xgboost(X_tr, y_tr, cfg, params=xgb_final["params"], seed=s, n_estimators=n)
            joblib.dump(model, f)
        out[f"xgboost|scale_pos_weight|{s}"] = {
            "model": "xgboost", "strategy": "scale_pos_weight", "seed": int(s),
            "variant": xgb_final["variant"], "n_estimators": n, "file": f, "obj": model,
            "train_time_s": secs, "pr_auc_ref": float(xgb_final["per_seed"][str(s)]["pr_auc"]),
        }
    return out


def predict_baseline(entry, X):
    from src.baselines import predict_xgb
    m = entry["obj"]
    return predict_xgb(m, X) if entry["model"] == "xgboost" else m.predict_proba(X)[:, 1]

def pred_name(key: str) -> str:
    """'mlp_embeddings|class_weight|19' -> 'mlp_embeddings_class_weight_19_test.npy'."""
    return key.replace("|", "_").replace("-", "det") + "_test.npy"


def verify_frozen_files(cfg, freeze) -> int:
    """Los pesos, los modelos y los calibradores son exactamente los que se congelaron (sha256)."""
    bad = []
    for key, expected in freeze["file_sha256"].items():
        rel = cfg["paths"]["calibrators_file"] if key == "calibrators" else freeze["runs"][key]["file"]
        if sha256_file(ROOT / rel) != expected:
            bad.append(key)
    if bad:
        raise RuntimeError(f"Archivos distintos a los congelados: {bad}")
    return len(freeze["file_sha256"])


def load_frozen_baselines(freeze) -> dict:
    return {k: joblib.load(ROOT / r["file"]) for k, r in freeze["runs"].items() if r["model"] in BASELINES}


def predict_all(data, freeze, cfg, baselines, vocab, out_dir=None) -> dict:
    """Predice con los 28 modelos congelados. Con out_dir guarda cada predicción (float64) y reutiliza
    las ya guardadas, así que se puede reanudar sin repetir lo hecho."""
    specs = {s["key"]: s for s in nn_run_specs(cfg)}
    out_dir = Path(out_dir) if out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    P = {}
    for key, r in freeze["runs"].items():
        f = out_dir / pred_name(key) if out_dir else None
        if f is not None and f.exists():
            P[key] = np.load(f)
            continue
        if r["model"] in BASELINES:
            p = predict_baseline({"model": r["model"], "obj": baselines[key]}, data["X"])
        else:
            p = predict_nn(specs[key], cfg, data["X"], data["idx"], vocab)
        p = np.asarray(p, dtype="float64")
        if not (np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1):
            raise ValueError(f"{key}: predicciones no finitas o fuera de [0, 1]")
        if f is not None:
            np.save(f, p)
        P[key] = p
    return P


def score_all(y, P, freeze, cfg) -> pd.DataFrame:
    """Una fila por corrida: PR-AUC, ROC-AUC, Brier y, para cada regla de umbral CONGELADO,
    umbral, confusión, precisión, recall, F1, tasa de alertas, costo y costo relativo."""
    y = np.asarray(y).astype(int).ravel()
    rows = []
    for key, p in P.items():
        r = freeze["runs"][key]
        row = {"key": key, "model": r["model"], "strategy": r["strategy"], "variant": r["variant"],
               "seed": r["seed"], "n": len(y), "n_fraud": int(y.sum()), "pr_floor": float(y.mean()),
               "pr_auc": pr_auc(y, p), "roc_auc": roc_auc(y, p), "brier": brier(y, p)}
        for rule, thr in r["thresholds"].items():
            m = metrics_at_threshold(y, p, thr, cfg)
            row[f"{rule}_thr"] = np.nan if thr is None else thr
            for k in ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "alert_rate", "cost", "cost_rel"):
                row[f"{rule}_{k}"] = m[k]
        rows.append(row)
    return pd.DataFrame(rows)