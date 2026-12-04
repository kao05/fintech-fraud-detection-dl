"""Etapa 4, Acción 3: reajuste de baselines y predicciones en dev de los modelos congelados.

Solo usa train y dev. Este módulo NO carga el test.
"""
from __future__ import annotations

import hashlib
import json

import joblib

from src.data import ROOT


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