"""Pruebas de src/evaluate_final.py (Etapa 4, Acción 1). Corren en segundos, con datos sintéticos."""
import json
import re
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.evaluate_final import (
    Calibrator, _WeightedAP, block_bootstrap, brier, choose_thresholds, compute_freeze_hash,
    day_blocks, ece, fit_calibrator, load_test_once, metrics_at_threshold,
    paired_block_bootstrap_diff, reliability_curve, topk_metrics, write_freeze,
)

ROOT = Path(__file__).resolve().parents[1]

# Ejemplo de 10 filas calculado a mano
Y10 = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
P10 = np.array([0.9, 0.8, 0.3, 0.7, 0.2, 0.2, 0.1, 0.1, 0.05, 0.05])
A10 = np.array([100, 50, 20, 10, 10, 10, 10, 10, 10, 10], dtype=float)


@pytest.fixture
def cfg():
    return {
        "paths": {
            "freeze_file": "reports/freeze.json",
            "test_lock": "reports/test_lock.json",
            "nn_final_configs": "reports/nn_final_configs.json",
        },
        "cost": {"c_FN": 10, "c_FP": 1, "target_precision": 0.5},
        "final_eval": {
            "thresholds": {"rules": ["target_precision", "min_cost", "best_f1"], "primary": "target_precision"},
            "bootstrap": {"n": 300, "block": "day", "seed": 19},
            "cost": {"amount_weighted": {"fp_fixed": [1, 5]}},
        },
        "xgb_search": {"final_config_file": "reports/xgb_final_config.json"},
    }


# ---------------------------------------------------------------- umbrales
def test_umbrales_a_mano(cfg):
    t = choose_thresholds(Y10, P10, cfg)
    assert t["target_precision"] == pytest.approx(0.2)   # menor umbral con precisión >= 0.5
    assert t["min_cost"] == pytest.approx(0.3)           # costo 1 (vs 30 sin marcar)
    assert t["best_f1"] == pytest.approx(0.3)            # F1 = 6/7


def test_umbrales_coinciden_con_fuerza_bruta(cfg):
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.15).astype(int)
    p = np.clip(0.15 + 0.5 * y * rng.random(400) + 0.3 * rng.random(400), 0, 1).round(2)  # con empates
    t = choose_thresholds(y, p, cfg)

    best_cost, best_thr = None, None
    ok_prec = []
    for thr in np.unique(p):
        flag = p >= thr
        tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
        if tp + fp and tp / (tp + fp) >= 0.5:
            ok_prec.append(thr)
        cost = 10 * (y.sum() - tp) + fp
        if best_cost is None or cost < best_cost:
            best_cost, best_thr = cost, thr
    assert t["target_precision"] == pytest.approx(min(ok_prec))
    assert t["min_cost"] == pytest.approx(best_thr)


def test_sin_umbral_si_no_alcanza_la_precision(cfg):
    t = choose_thresholds([1, 0], [0.4, 0.6], {**cfg, "cost": {**cfg["cost"], "target_precision": 0.9}})
    assert t["target_precision"] is None


def test_regla_desconocida(cfg):
    cfg["final_eval"]["thresholds"]["rules"] = ["inventada"]
    with pytest.raises(ValueError):
        choose_thresholds(Y10, P10, cfg)


def test_puntajes_con_nan_se_rechazan(cfg):
    with pytest.raises(ValueError):
        choose_thresholds([1, 0], [0.5, np.nan], cfg)


# ------------------------------------------------- métricas en un umbral
def test_metricas_en_umbral_a_mano(cfg):
    m = metrics_at_threshold(Y10, P10, 0.3, cfg)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 0, 6)
    assert m["precision"] == pytest.approx(0.75)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(6 / 7)
    assert m["cost"] == 1 and m["cost_rel"] == pytest.approx(1 / 30)
    assert m["alert_rate"] == pytest.approx(0.4)


def test_costo_ponderado_por_importe(cfg):
    m = metrics_at_threshold(Y10, P10, 0.7, cfg, amounts=A10)   # marca filas 0, 1 y 3
    assert m["amount_captured_pct"] == pytest.approx(150 / 170)
    assert m["amount_cost_fp1"] == pytest.approx(20 + 1)
    assert m["amount_cost_fp5"] == pytest.approx(20 + 5)
    assert m["amount_cost_rel_fp1"] == pytest.approx(21 / 170)


def test_sin_umbral_da_nan(cfg):
    m = metrics_at_threshold(Y10, P10, None, cfg)
    assert m["threshold"] is None and np.isnan(m["precision"]) and np.isnan(m["cost"])


def test_umbral_alto_no_marca_nada(cfg):
    m = metrics_at_threshold(Y10, P10, 2.0, cfg)
    assert m["tp"] == 0 and m["fp"] == 0 and m["cost_rel"] == pytest.approx(1.0)


def test_topk_a_mano():
    r = topk_metrics(Y10, P10, [0.2, 0.5])
    assert r[0.2]["k"] == 2 and r[0.2]["precision"] == 1.0 and r[0.2]["recall"] == pytest.approx(2 / 3)
    assert r[0.5]["k"] == 5 and r[0.5]["precision"] == pytest.approx(0.6) and r[0.5]["recall"] == 1.0


def test_topk_es_determinista_con_empates():
    p = np.full(10, 0.5)
    assert topk_metrics(Y10, p, [0.3]) == topk_metrics(Y10, p, [0.3])


# ------------------------------------------------------------ calibración
def test_brier_y_ece_casos_pequenos():
    assert brier([1, 0], [1.0, 0.0]) == 0.0
    assert brier([1, 0], [0.5, 0.5]) == pytest.approx(0.25)
    y = np.array([0, 1] * 50)
    assert ece(y, np.full(100, 0.5), bins=5) == pytest.approx(0.0)        # calibrada
    assert ece(np.zeros(100), np.ones(100), bins=5) == pytest.approx(1.0)  # peor caso


def test_curva_de_confiabilidad_suma_n():
    rng = np.random.default_rng(1)
    p = rng.random(500)
    y = (rng.random(500) < p).astype(int)
    for binning in ("quantile", "uniform"):
        c = reliability_curve(y, p, bins=10, binning=binning)
        assert c["count"].sum() == 500
        assert np.all((c["frac_pos"] >= 0) & (c["frac_pos"] <= 1))


@pytest.mark.parametrize("kind", ["isotonic", "platt"])
def test_calibrador_monotono_y_mejora_brier(kind):
    rng = np.random.default_rng(2)
    q = rng.random(4000) ** 3                       # probabilidad real
    y = (rng.random(4000) < q).astype(int)
    p = np.clip(q ** 0.3, 0.001, 0.999)             # puntaje mal calibrado, mismo ranking
    cal = fit_calibrator(y, p, kind)
    grid = np.linspace(0.001, 0.999, 300)
    out = cal.predict(grid)
    assert np.all(np.diff(out) >= -1e-12) and out.min() >= 0 and out.max() <= 1
    assert brier(y, cal.predict(p)) < brier(y, p)
    assert average_precision_score(y, cal.predict(p)) == pytest.approx(average_precision_score(y, p), abs=0.02)


@pytest.mark.parametrize("kind", ["isotonic", "platt", "none"])
def test_calibrador_serializable(kind):
    rng = np.random.default_rng(3)
    p = rng.random(300)
    y = (rng.random(300) < p).astype(int)
    cal = fit_calibrator(y, p, kind)
    again = Calibrator.from_dict(json.loads(json.dumps(cal.to_dict())))
    assert np.allclose(cal.predict(p), again.predict(p))


# ---------------------------------------------------------------- bootstrap
def _datos_bootstrap(n_seeds=3, seed=0):
    rng = np.random.default_rng(seed)
    n = 6000
    dias = rng.integers(0, 20, n)
    y = (rng.random(n) < 0.1).astype(int)
    buena = [y * 1.5 + rng.normal(size=n) for _ in range(n_seeds)]
    mala = [rng.normal(size=n) for _ in range(n_seeds)]
    return y, dias, buena, mala


def test_ap_ponderado_con_pesos_1_coincide_con_sklearn():
    rng = np.random.default_rng(4)
    y = (rng.random(2000) < 0.1).astype(int)
    p = np.round(rng.random(2000), 2)  # con empates
    assert _WeightedAP(y, p)(np.ones(2000)) == pytest.approx(average_precision_score(y, p))


def test_dias_como_bloques():
    assert list(day_blocks([0, 86399, 86400, 200000])) == [0, 0, 1, 2]


def test_bootstrap_reproducible_y_semilla_cambia_resultado():
    y, dias, buena, _ = _datos_bootstrap()
    a = block_bootstrap(y, buena, dias, n=200, seed=7)
    b = block_bootstrap(y, buena, dias, n=200, seed=7)
    c = block_bootstrap(y, buena, dias, n=200, seed=8)
    assert a == b and a["ci_low"] != c["ci_low"]
    assert a["ci_low"] <= a["estimate"] <= a["ci_high"]


def test_diferencia_emparejada_detecta_una_mejora_real():
    y, dias, buena, mala = _datos_bootstrap()
    r = paired_block_bootstrap_diff(y, buena, mala, dias, n=300, seed=19)
    assert r["affirmed"] and r["direction"] == "a>b" and r["ci_low"] > 0 and r["same_sign"]
    inv = paired_block_bootstrap_diff(y, mala, buena, dias, n=300, seed=19)
    assert inv["direction"] == "a<b" and inv["ci_high"] < 0


def test_diferencia_de_modelos_identicos_no_se_afirma():
    y, dias, buena, _ = _datos_bootstrap()
    r = paired_block_bootstrap_diff(y, buena, buena, dias, n=200, seed=19)
    assert r["diff"] == 0 and not r["affirmed"] and not r["excludes_zero"]


def test_un_solo_vector_se_empareja_con_todas_las_semillas():
    y, dias, buena, mala = _datos_bootstrap()
    r = paired_block_bootstrap_diff(y, buena, [mala[0]], dias, n=200, seed=19)   # p. ej. logística
    assert len(r["per_seed_diff"]) == 3


def test_metrica_arbitraria_y_ruta_lenta():
    from sklearn.metrics import roc_auc_score
    y, dias, buena, mala = _datos_bootstrap(n_seeds=2)
    r = paired_block_bootstrap_diff(y, buena, mala, dias, metric=roc_auc_score, n=60, seed=19)
    assert r["diff"] > 0.2 and r["affirmed"]


def test_longitudes_distintas_fallan():
    y, dias, buena, mala = _datos_bootstrap()
    with pytest.raises(ValueError):
        paired_block_bootstrap_diff(y, buena, mala[:2], dias, n=10)


# ------------------------------------------------------ guardia del test
@pytest.fixture
def proyecto(tmp_path, cfg):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "nn_final_configs.json").write_text(json.dumps({"mlp": {"lr": 0.003}}), encoding="utf-8")
    return tmp_path


def _loader_falso(visto):
    def loader(cfg, name):
        visto.append(name)
        return {"X": None, "idx": None, "y": None, "meta": None}
    return loader


def test_sin_congelar_no_se_puede_cargar_el_test(proyecto, cfg):
    visto = []
    with pytest.raises(FileNotFoundError):
        load_test_once(cfg, root=proyecto, loader=_loader_falso(visto))
    assert visto == [] and not (proyecto / cfg["paths"]["test_lock"]).exists()


def test_candado_se_escribe_antes_de_cargar_y_bloquea_la_segunda_vez(proyecto, cfg):
    write_freeze(cfg, {"thresholds": {}}, root=proyecto)
    lock = proyecto / cfg["paths"]["test_lock"]

    def loader(cfg_, name):
        assert lock.exists(), "el candado debe existir antes de leer el test"
        assert name == "test"
        return {"ok": True}

    assert load_test_once(cfg, root=proyecto, loader=loader) == {"ok": True}
    with pytest.raises(RuntimeError, match="ya se evaluó"):
        load_test_once(cfg, root=proyecto, loader=loader)


def test_reevaluacion_por_error_queda_registrada(proyecto, cfg):
    write_freeze(cfg, {}, root=proyecto)
    visto = []
    load_test_once(cfg, root=proyecto, loader=_loader_falso(visto))
    load_test_once(cfg, root=proyecto, loader=_loader_falso(visto), reevaluation_reason="bug al alinear columnas")
    lock = json.loads((proyecto / cfg["paths"]["test_lock"]).read_text(encoding="utf-8"))
    assert lock["reevaluations"][0]["reason"] == "bug al alinear columnas" and len(visto) == 2


def test_cambiar_la_config_o_las_configs_finales_invalida_la_congelacion(proyecto, cfg):
    write_freeze(cfg, {}, root=proyecto)
    otra = json.loads(json.dumps(cfg))
    otra["cost"]["c_FN"] = 20
    with pytest.raises(RuntimeError, match="hash"):
        load_test_once(otra, root=proyecto, loader=_loader_falso([]))
    (proyecto / "reports" / "nn_final_configs.json").write_text(json.dumps({"mlp": {"lr": 0.1}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="hash"):
        load_test_once(cfg, root=proyecto, loader=_loader_falso([]))
    assert not (proyecto / cfg["paths"]["test_lock"]).exists()


def test_el_hash_no_depende_de_saltos_de_linea(proyecto, cfg):
    h1 = compute_freeze_hash(cfg, proyecto)
    p = proyecto / "reports" / "nn_final_configs.json"
    p.write_bytes(p.read_bytes().replace(b"{", b"{\r\n"))
    assert compute_freeze_hash(cfg, proyecto) == h1


def test_no_se_puede_recongelar_despues_del_test(proyecto, cfg):
    write_freeze(cfg, {}, root=proyecto)
    load_test_once(cfg, root=proyecto, loader=_loader_falso([]))
    with pytest.raises(RuntimeError):
        write_freeze(cfg, {}, root=proyecto)


# ------------------------------------- nadie más carga el test (estructural)
_PATRON = re.compile(r"""load_split\([^)]*["']test["']""")


def _fuentes_vigiladas():
    for f in (ROOT / "src").glob("*.py"):
        if f.name not in ("evaluate_final.py", "evaluate.py"):   # aquí vive la guardia
            yield f.name, f.read_text(encoding="utf-8")
    for pat in ("03_*.ipynb", "04_*.ipynb"):
        for nb in (ROOT / "notebooks").glob(pat):
            celdas = json.loads(nb.read_text(encoding="utf-8")).get("cells", [])
            yield nb.name, "\n".join("".join(c.get("source", [])) for c in celdas if c.get("cell_type") == "code")


def test_ningun_otro_archivo_carga_el_split_de_test():
    culpables = [nombre for nombre, texto in _fuentes_vigiladas() if _PATRON.search(texto)]
    assert culpables == [], f"Cargan el test fuera de load_test_once: {culpables}"