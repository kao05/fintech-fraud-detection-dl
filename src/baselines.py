"""Etapa 4, Acción 2: baselines y búsqueda acotada de XGBoost en dev.

* ``fit_logreg`` / ``fit_xgboost`` / ``predict_xgb``: se reutilizan en la Acción 3 (reajuste).
* ``sample_xgb_trials`` + ``run_xgb_search``: 20 configuraciones aleatorias con ``seeds[0]``,
  las ``n_finalists`` mejores se repiten con las demás semillas y se elige la de mejor media en dev.
  Cada corrida deja una fila en ``reports/results.csv`` (``stage = baseline``,
  ``variant = xgb_trial_XX``) y la búsqueda se puede REANUDAR: lo ya registrado no se recalcula.

Solo se usa train y dev. Este módulo no carga el test.
"""
from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.evaluate_final import _threshold_table

RESULT_COLUMNS = [
    "exp_id", "timestamp", "stage", "model", "variant", "cost_strategy", "seed", "hyperparams",
    "n_features", "best_iter", "train_time_s", "pr_auc_train", "pr_auc", "roc_auc", "recall_at_p",
    "f1_max", "min_cost", "min_cost_rel", "notes",
]
REF_VARIANT = "xgb_ref_stage3"


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Métricas en dev (mismas definiciones que la Etapa 3)
# ---------------------------------------------------------------------------
def dev_metrics(y, p, cfg) -> dict:
    """PR-AUC, ROC-AUC, recall a precisión fija, F1 máximo y costo mínimo (absoluto y relativo)."""
    y = np.asarray(y).astype(int).ravel()
    p = np.asarray(p, dtype=float).ravel()
    c_fn, c_fp = cfg["cost"]["c_FN"], cfg["cost"]["c_FP"]
    target = cfg["cost"]["target_precision"]
    n_pos = int(y.sum())
    thr, tp, fp = _threshold_table(y, p)
    ok = (tp / (tp + fp)) >= target
    min_cost = min(float((c_fn * (n_pos - tp) + c_fp * fp).min()), float(c_fn * n_pos))
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "recall_at_p": float(tp[ok].max() / n_pos) if ok.any() else 0.0,
        "f1_max": float((2 * tp / (tp + fp + n_pos)).max()),
        "min_cost": min_cost,
        "min_cost_rel": min_cost / (c_fn * n_pos),
    }


# ---------------------------------------------------------------------------
# Registro en results.csv
# ---------------------------------------------------------------------------
def log_row(row: dict, path) -> None:
    """Agrega una fila a results.csv respetando el encabezado que ya tenga."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        with open(path, "r", encoding="utf-8", newline="") as f:
            header = next(csv.reader(f))
        with open(path, "rb") as f:
            f.seek(-1, 2)
            needs_newline = f.read(1) not in (b"\n", b"\r")
        with open(path, "a", encoding="utf-8", newline="") as f:
            if needs_newline:
                f.write("\n")
            csv.DictWriter(f, fieldnames=header, extrasaction="ignore").writerow(row)
    else:
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, extrasaction="ignore")
            w.writeheader()
            w.writerow(row)


def _load_done(path) -> dict:
    """{(variant, seed): fila} de las corridas XGBoost de la búsqueda ya registradas."""
    path = Path(path)
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    df = df[(df["model"] == "xgboost") & (df["stage"] == "baseline")
            & df["variant"].astype(str).str.startswith(("xgb_trial_", REF_VARIANT))]
    return {(r["variant"], int(r["seed"])): r for r in df.to_dict("records")}


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
def fit_logreg(X, y, cfg, C: float | None = None):
    """Regresión logística con pesos de clase 'balanced' (= los de ``compute_class_weights``)."""
    lr_cfg = cfg["baselines"]["logreg"]
    model = LogisticRegression(C=0.1 if C is None else C, class_weight="balanced",
                               max_iter=lr_cfg["max_iter"])
    t0 = time.time()
    model.fit(X, y)
    return model, time.time() - t0


def scale_pos_weight_from(y, cfg) -> float:
    spw = cfg["baselines"]["xgboost"].get("scale_pos_weight")
    if spw is not None:
        return float(spw)
    y = np.asarray(y).astype(int)
    return float((y == 0).sum() / (y == 1).sum())


def fit_xgboost(X, y, cfg, params: dict | None = None, seed: int | None = None,
                eval_set=None, n_estimators: int | None = None):
    """Entrena XGBoost.

    * Con ``eval_set`` = (X_dev, y_dev): early stopping sobre aucpr en dev (``n_estimators_max`` árboles
      como tope); el número de árboles sale de dev.
    * Sin ``eval_set``: ``n_estimators`` fijo (reajuste de la Acción 3: ``best_iter + 1``).
    ``params`` pisa los de ``baselines.xgboost.params`` (tasa, profundidad, etc.).
    Devuelve (modelo, segundos).
    """
    import xgboost as xgb

    base = dict(cfg["baselines"]["xgboost"]["params"])
    base.update(params or {})
    base["scale_pos_weight"] = scale_pos_weight_from(y, cfg)
    base["random_state"] = cfg["seeds"][0] if seed is None else seed
    base["n_jobs"] = cfg["runtime"]["n_threads"]
    if eval_set is not None:
        base["n_estimators"] = cfg["xgb_search"]["n_estimators_max"]
        base["early_stopping_rounds"] = cfg["xgb_search"]["early_stopping_rounds"]
    else:
        if n_estimators is None:
            raise ValueError("Sin eval_set hay que indicar n_estimators")
        base["n_estimators"] = int(n_estimators)
    model = xgb.XGBClassifier(**base)
    t0 = time.time()
    if eval_set is not None:
        model.fit(X, y, eval_set=[eval_set], verbose=False)
    else:
        model.fit(X, y, verbose=False)
    return model, time.time() - t0


def best_iteration(model):
    """Índice (base 0) del mejor árbol, o None si no hubo early stopping."""
    try:
        return int(model.best_iteration)
    except AttributeError:
        return None


def predict_xgb(model, X) -> np.ndarray:
    """Probabilidad de fraude usando solo los árboles hasta el mejor (si hubo early stopping)."""
    bi = best_iteration(model)
    if bi is None:
        return model.predict_proba(X)[:, 1]
    return model.predict_proba(X, iteration_range=(0, bi + 1))[:, 1]


# ---------------------------------------------------------------------------
# Búsqueda aleatoria
# ---------------------------------------------------------------------------
def reference_params(cfg) -> dict:
    """Configuración de XGBoost de la Etapa 3 (referencia), con los valores por defecto de la librería
    en los hiperparámetros que la búsqueda añade."""
    p = cfg["baselines"]["xgboost"]["params"]
    return {
        "learning_rate": p["learning_rate"], "max_depth": p["max_depth"],
        "min_child_weight": 1, "subsample": p["subsample"],
        "colsample_bytree": p["colsample_bytree"], "reg_lambda": 1,
    }


def sample_xgb_trials(cfg) -> list[dict]:
    """``n_trials`` configuraciones aleatorias y distintas. Reproducible y con la propiedad de prefijo:
    las primeras k son las mismas para cualquier n_trials >= k."""
    sc = cfg["xgb_search"]
    space, n = sc["space"], sc["n_trials"]
    rng = np.random.default_rng(sc["seed"])
    trials, seen = [], set()
    while len(trials) < n:
        t = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        key = tuple(t.items())
        if key in seen:
            continue
        seen.add(key)
        trials.append(t)
    return trials


def _run_one(cfg, variant, params, seed, data, done, results_path, note):
    X_tr, y_tr, X_dv, y_dv = data
    if (variant, seed) in done:
        r = done[(variant, seed)]
        return {"variant": variant, "seed": seed, "pr_auc": float(r["pr_auc"]),
                "best_iter": int(r["best_iter"]), "reused": True}

    model, secs = fit_xgboost(X_tr, y_tr, cfg, params=params, seed=seed, eval_set=(X_dv, y_dv))
    p_dv, p_tr = predict_xgb(model, X_dv), predict_xgb(model, X_tr)
    m = dev_metrics(y_dv, p_dv, cfg)
    bi = best_iteration(model)
    row = {
        "exp_id": f"baseline_xgboost_{variant}_s{seed}",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": "baseline", "model": "xgboost", "variant": variant,
        "cost_strategy": "scale_pos_weight", "seed": seed,
        "hyperparams": json.dumps({**params, "scale_pos_weight": round(scale_pos_weight_from(y_tr, cfg), 4),
                                   "n_estimators_max": cfg["xgb_search"]["n_estimators_max"],
                                   "early_stopping_rounds": cfg["xgb_search"]["early_stopping_rounds"]}),
        "n_features": X_tr.shape[1], "best_iter": bi, "train_time_s": round(secs, 1),
        "pr_auc_train": float(average_precision_score(y_tr, p_tr)), **m, "notes": note,
    }
    log_row(row, results_path)
    return {"variant": variant, "seed": seed, "pr_auc": m["pr_auc"], "best_iter": bi, "reused": False}


def run_xgb_search(cfg, X_tr, y_tr, X_dv, y_dv, root=None, verbose: bool = True):
    """Búsqueda acotada de XGBoost en dev (Acción 2).

    Fase A: configuración de referencia de la Etapa 3 + ``n_trials`` aleatorias con ``seeds[0]``.
    Fase B: las ``n_finalists`` mejores (por PR-AUC en dev) se repiten con las otras semillas.
    Se elige la de mejor PR-AUC medio entre semillas y se escribe ``xgb_search.final_config_file``.
    Devuelve (configuración final, DataFrame con todas las corridas).
    """
    root = Path(root) if root else _project_root()
    sc = cfg["xgb_search"]
    results_path = root / cfg["results"]["path"]
    seeds = list(cfg["seeds"])
    data = (X_tr, np.asarray(y_tr).astype(int), X_dv, np.asarray(y_dv).astype(int))
    done = _load_done(results_path)

    entries = []
    if sc.get("include_default", True):
        entries.append((REF_VARIANT, reference_params(cfg)))
    entries += [(f"xgb_trial_{i + 1:02d}", t) for i, t in enumerate(sample_xgb_trials(cfg))]
    params_of = dict(entries)

    def go(variant, seed, note):
        r = _run_one(cfg, variant, params_of[variant], seed, data, done, results_path, note)
        done[(variant, seed)] = {"pr_auc": r["pr_auc"], "best_iter": r["best_iter"]}
        if verbose:
            tag = "reutilizada" if r["reused"] else "entrenada"
            print(f"[{variant} | semilla {seed}] PR-AUC dev = {r['pr_auc']:.4f}  best_iter = {r['best_iter']}  ({tag})")
        return r

    # Fase A
    phase_a = [go(v, seeds[0], "Etapa 4, Acción 2: fase A (semilla principal)") for v, _ in entries]
    finalists = [r["variant"] for r in sorted(phase_a, key=lambda r: -r["pr_auc"])[: sc["n_finalists"]]]
    if verbose:
        print("Finalistas:", finalists)

    # Fase B
    per_variant = {v: {seeds[0]: next(r for r in phase_a if r["variant"] == v)} for v in finalists}
    for v in finalists:
        for s in seeds[1:]:
            per_variant[v][s] = go(v, s, "Etapa 4, Acción 2: fase B (finalista con otras semillas)")

    stats = {v: (float(np.mean([r["pr_auc"] for r in rs.values()])),
                 float(np.std([r["pr_auc"] for r in rs.values()], ddof=0)))
             for v, rs in per_variant.items()}
    winner = max(stats, key=lambda v: stats[v][0])
    ref_stats = None
    if REF_VARIANT in per_variant:
        ref_stats = stats[REF_VARIANT]

    final = {
        "variant": winner,
        "params": params_of[winner],
        "scale_pos_weight": round(scale_pos_weight_from(data[1], cfg), 4),
        "n_estimators_max": sc["n_estimators_max"],
        "early_stopping_rounds": sc["early_stopping_rounds"],
        "seeds": seeds,
        "per_seed": {str(s): {"pr_auc": r["pr_auc"], "best_iter": r["best_iter"],
                              "refit_n_estimators": int(r["best_iter"]) + 1}
                     for s, r in per_variant[winner].items()},
        "pr_auc_dev_mean": stats[winner][0],
        "pr_auc_dev_std": stats[winner][1],
        "finalists": {v: {"mean": m, "std": sd} for v, (m, sd) in stats.items()},
        "reference_stage3_in_finalists": ref_stats is not None,
        "n_trials": sc["n_trials"],
    }
    out = root / sc["final_config_file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    if verbose:
        print(f"Ganadora: {winner}  PR-AUC dev = {final['pr_auc_dev_mean']:.4f} ± {final['pr_auc_dev_std']:.4f}")
        print(f"Config guardada en {out}")

    df = pd.read_csv(results_path)
    table = df[(df["model"] == "xgboost") & df["variant"].astype(str).str.startswith(("xgb_trial_", REF_VARIANT))]
    return final, table.reset_index(drop=True)