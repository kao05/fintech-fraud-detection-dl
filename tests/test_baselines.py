"""Pruebas de src/baselines.py (Etapa 4, Acción 2). Datos sintéticos pequeños; corren en segundos."""
import json

import numpy as np
import pandas as pd
import pytest

from src.baselines import (
    REF_VARIANT, RESULT_COLUMNS, best_iteration, dev_metrics, fit_logreg, fit_xgboost, log_row,
    predict_xgb, reference_params, run_xgb_search, sample_xgb_trials,
)


@pytest.fixture
def cfg():
    return {
        "seeds": [19, 69, 79],
        "cost": {"c_FN": 10, "c_FP": 1, "target_precision": 0.5},
        "results": {"path": "reports/results.csv"},
        "runtime": {"n_threads": 2},
        "baselines": {
            "logreg": {"max_iter": 200},
            "xgboost": {"params": {"n_estimators": 2000, "learning_rate": 0.05, "max_depth": 6,
                                   "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist",
                                   "eval_metric": "aucpr"},
                        "scale_pos_weight": None},
        },
        "xgb_search": {
            "n_trials": 3, "n_finalists": 2, "seed": 19, "include_default": True,
            "n_estimators_max": 60, "early_stopping_rounds": 8,
            "final_config_file": "reports/xgb_final_config.json",
            "space": {"learning_rate": [0.1, 0.2], "max_depth": [2, 3, 4], "min_child_weight": [1, 5],
                      "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.5, 0.8], "reg_lambda": [1, 5]},
        },
    }


@pytest.fixture
def datos():
    rng = np.random.default_rng(0)
    n, d = 4000, 12
    X = pd.DataFrame(rng.normal(size=(n, d)), columns=[f"f{i}" for i in range(d)])
    y = (X["f0"] + 0.5 * X["f1"] + rng.normal(scale=1.0, size=n) > 1.8).astype(int).to_numpy()
    cut = 3000
    return X.iloc[:cut], y[:cut], X.iloc[cut:], y[cut:]


def test_trials_reproducibles_distintos_y_con_prefijo(cfg):
    a = sample_xgb_trials(cfg)
    assert a == sample_xgb_trials(cfg) and len(a) == 3
    assert len({tuple(t.items()) for t in a}) == 3
    for t in a:
        for k, v in t.items():
            assert v in cfg["xgb_search"]["space"][k]
    cfg["xgb_search"]["n_trials"] = 10
    assert sample_xgb_trials(cfg)[:3] == a            # propiedad de prefijo


def test_referencia_usa_la_config_de_la_etapa_3(cfg):
    r = reference_params(cfg)
    assert r["learning_rate"] == 0.05 and r["max_depth"] == 6 and r["colsample_bytree"] == 0.8


def test_dev_metrics_clasificador_perfecto_y_costo(cfg):
    y = np.array([1, 1, 0, 0, 0, 0])
    m = dev_metrics(y, np.array([0.9, 0.8, 0.3, 0.2, 0.1, 0.05]), cfg)
    assert m["pr_auc"] == pytest.approx(1.0) and m["roc_auc"] == pytest.approx(1.0)
    assert m["recall_at_p"] == 1.0 and m["f1_max"] == pytest.approx(1.0) and m["min_cost_rel"] == 0.0


def test_xgboost_con_early_stopping_y_reajuste(cfg, datos):
    X_tr, y_tr, X_dv, y_dv = datos
    model, _ = fit_xgboost(X_tr, y_tr, cfg, params={"max_depth": 3, "learning_rate": 0.2},
                           seed=19, eval_set=(X_dv, y_dv))
    bi = best_iteration(model)
    assert bi is not None and bi < 60
    p = predict_xgb(model, X_dv)
    assert p.shape == (len(X_dv),) and np.all((p >= 0) & (p <= 1))
    refit, _ = fit_xgboost(X_tr, y_tr, cfg, params={"max_depth": 3, "learning_rate": 0.2},
                           seed=19, n_estimators=bi + 1)
    assert best_iteration(refit) is None and refit.get_params()["n_estimators"] == bi + 1
    assert np.allclose(predict_xgb(refit, X_dv), p, atol=1e-5)    # mismos árboles => mismas predicciones


def test_sin_eval_set_exige_n_estimators(cfg, datos):
    X_tr, y_tr, *_ = datos
    with pytest.raises(ValueError):
        fit_xgboost(X_tr, y_tr, cfg)


def test_logreg(cfg, datos):
    X_tr, y_tr, X_dv, y_dv = datos
    model, _ = fit_logreg(X_tr, y_tr, cfg, C=0.1)
    assert dev_metrics(y_dv, model.predict_proba(X_dv)[:, 1], cfg)["pr_auc"] > y_dv.mean()


def test_log_row_respeta_encabezado_y_salto_de_linea(tmp_path):
    p = tmp_path / "results.csv"
    p.write_text("exp_id,stage,notes\na,baseline,x", encoding="utf-8")      # sin salto final
    log_row({"exp_id": "b", "stage": "nn", "notes": "y", "extra": "se ignora"}, p)
    df = pd.read_csv(p)
    assert list(df.columns) == ["exp_id", "stage", "notes"] and list(df["exp_id"]) == ["a", "b"]


def test_busqueda_completa_registra_filas_y_se_reanuda(cfg, datos, tmp_path):
    X_tr, y_tr, X_dv, y_dv = datos
    final, tabla = run_xgb_search(cfg, X_tr, y_tr, X_dv, y_dv, root=tmp_path, verbose=False)

    df = pd.read_csv(tmp_path / "reports" / "results.csv")
    assert list(df.columns) == RESULT_COLUMNS
    # referencia + 3 pruebas con la semilla principal, y 2 finalistas x 2 semillas más
    assert len(df) == 4 + 2 * 2 and (df["stage"] == "baseline").all() and (df["model"] == "xgboost").all()
    assert set(df["variant"]) <= {REF_VARIANT, "xgb_trial_01", "xgb_trial_02", "xgb_trial_03"}
    assert df["best_iter"].notna().all() and df["pr_auc"].between(0, 1).all()

    cfg_final = json.loads((tmp_path / "reports" / "xgb_final_config.json").read_text(encoding="utf-8"))
    assert cfg_final == json.loads(json.dumps(final))
    assert set(cfg_final["per_seed"]) == {"19", "69", "79"}
    assert all(v["refit_n_estimators"] == v["best_iter"] + 1 for v in cfg_final["per_seed"].values())
    assert cfg_final["pr_auc_dev_mean"] == pytest.approx(
        np.mean([v["pr_auc"] for v in cfg_final["per_seed"].values()]))
    assert len(tabla) == len(df)

    # segunda ejecución: todo reutilizado, ninguna fila nueva y el mismo ganador
    final2, _ = run_xgb_search(cfg, X_tr, y_tr, X_dv, y_dv, root=tmp_path, verbose=False)
    assert len(pd.read_csv(tmp_path / "reports" / "results.csv")) == len(df)
    assert final2["variant"] == final["variant"]