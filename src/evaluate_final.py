"""Etapa 4, Acción 1: evaluación final.

Funciones nuevas que se suman a ``src/evaluate.py`` (Etapa 3). Ninguna depende de
la firma de las funciones anteriores; todas usan la convención ``p >= thr``.

Contenido
---------
* Umbrales (solo dev):   ``choose_thresholds``
* Métricas en un umbral: ``metrics_at_threshold``, ``topk_metrics``
* Calibración:           ``brier``, ``ece``, ``reliability_curve``, ``fit_calibrator``, ``Calibrator``
* Incertidumbre:         ``day_blocks``, ``block_bootstrap``, ``paired_block_bootstrap_diff``
* Guardia del test:      ``compute_freeze_hash``, ``write_freeze``, ``load_test_once``
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

_NAN = float("nan")


# ---------------------------------------------------------------------------
# Utilidades internas
# ---------------------------------------------------------------------------
def _as_arrays(y, p):
    y = np.asarray(y).astype(int).ravel()
    p = np.asarray(p, dtype=float).ravel()
    if y.shape != p.shape:
        raise ValueError(f"y y p deben tener la misma longitud ({y.shape} vs {p.shape})")
    if not np.all(np.isfinite(p)):
        raise ValueError("Los puntajes contienen NaN o infinitos")
    return y, p


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _threshold_table(y: np.ndarray, p: np.ndarray):
    """Umbrales distintos (de mayor a menor) con TP y FP acumulados al marcar ``p >= thr``.

    Los empates se marcan juntos, igual que ``p >= thr``.
    """
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(ps) != 0), len(ps) - 1]
    tp = np.cumsum(ys)[last]
    fp = (last + 1) - tp
    return ps[last], tp, fp


# ---------------------------------------------------------------------------
# 1. Umbrales: se eligen SOLO con dev
# ---------------------------------------------------------------------------
def choose_thresholds(y_dev, p_dev, cfg) -> dict:
    """Umbral de cada regla de ``cfg['final_eval']['thresholds']['rules']`` usando solo dev.

    * ``target_precision``: el MENOR umbral cuya precisión en dev es >= ``cost.target_precision``
      (máximo recall con esa precisión). ``None`` si ninguno la alcanza.
    * ``min_cost``: umbral de costo esperado mínimo (``c_FN * FN + c_FP * FP``).
      ``None`` si no marcar nada es igual o mejor.
    * ``best_f1``: umbral de F1 máximo (en empate, el más alto). ``None`` si no hay positivos.
    """
    y, p = _as_arrays(y_dev, p_dev)
    rules = cfg["final_eval"]["thresholds"]["rules"]
    c_fn, c_fp = cfg["cost"]["c_FN"], cfg["cost"]["c_FP"]
    target = cfg["cost"]["target_precision"]
    n_pos = int(y.sum())
    thr, tp, fp = _threshold_table(y, p)

    out: dict = {}
    for rule in rules:
        if n_pos == 0:
            out[rule] = None
        elif rule == "target_precision":
            ok = np.flatnonzero(tp / (tp + fp) >= target)
            out[rule] = float(thr[ok[-1]]) if ok.size else None
        elif rule == "min_cost":
            cost = c_fn * (n_pos - tp) + c_fp * fp
            best = int(np.argmin(cost))
            out[rule] = float(thr[best]) if cost[best] < c_fn * n_pos else None
        elif rule == "best_f1":
            f1 = 2 * tp / (tp + fp + n_pos)
            best = int(np.argmax(f1))
            out[rule] = float(thr[best]) if f1[best] > 0 else None
        else:
            raise ValueError(f"Regla de umbral desconocida: {rule!r}")
    return out


# ---------------------------------------------------------------------------
# 2. Métricas en un umbral y presupuesto de alertas
# ---------------------------------------------------------------------------
def _fmt(v) -> str:
    return f"{v:g}"


def metrics_at_threshold(y, p, thr, cfg, amounts=None) -> dict:
    """Matriz de confusión, precisión, recall, F1, costo, costo relativo y tasa de alertas.

    * ``cost_rel`` = costo / (c_FN * positivos), es decir, relativo a no marcar nada.
    * Con ``amounts`` (importe crudo por fila) añade el costo ponderado por importe:
      el FN cuesta su importe y el FP un costo fijo (``final_eval.cost.amount_weighted.fp_fixed``),
      el porcentaje del importe fraudulento capturado y los costos relativos.
    * Si ``thr`` es ``None`` (no existe umbral) todas las métricas salen NaN.
    """
    y, p = _as_arrays(y, p)
    c_fn, c_fp = cfg["cost"]["c_FN"], cfg["cost"]["c_FP"]
    fp_fixed = list(cfg["final_eval"]["cost"]["amount_weighted"]["fp_fixed"])
    n, n_pos = len(y), int(y.sum())

    flag = np.zeros(n, dtype=bool) if thr is None else (p >= thr)
    pos = y == 1
    tp = int((flag & pos).sum())
    fp = int((flag & ~pos).sum())
    fn = n_pos - tp
    tn = n - n_pos - fp

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / n_pos if n_pos else _NAN
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    cost = c_fn * fn + c_fp * fp

    m = {
        "threshold": None if thr is None else float(thr),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "alert_rate": float(flag.mean()),
        "cost": float(cost),
        "cost_rel": cost / (c_fn * n_pos) if n_pos else _NAN,
    }

    if amounts is not None:
        a = np.asarray(amounts, dtype=float).ravel()
        if a.shape != y.shape:
            raise ValueError("amounts debe tener la misma longitud que y")
        total = float(a[pos].sum())
        missed = float(a[pos & ~flag].sum())
        m["amount_captured_pct"] = (float(a[pos & flag].sum()) / total) if total > 0 else _NAN
        for v in fp_fixed:
            c = missed + v * fp
            m[f"amount_cost_fp{_fmt(v)}"] = c
            m[f"amount_cost_rel_fp{_fmt(v)}"] = c / total if total > 0 else _NAN

    if thr is None:
        m = {k: _NAN for k in m} | {"threshold": None}
    return m


def topk_metrics(y, p, fracs) -> dict:
    """Precisión y recall al marcar el top ``frac`` de las transacciones por puntaje.

    ``k = ceil(frac * n)``. Los empates en el corte se rompen por posición (orden estable),
    así que el resultado es determinista. Devuelve ``{frac: {k, threshold, precision, recall}}``.
    """
    y, p = _as_arrays(y, p)
    n, n_pos = len(y), int(y.sum())
    order = np.argsort(-p, kind="mergesort")
    ctp = np.cumsum(y[order])
    ps = p[order]
    out = {}
    for f in fracs:
        k = min(n, max(1, int(math.ceil(f * n - 1e-9))))
        tp = int(ctp[k - 1])
        out[f] = {
            "k": k,
            "threshold": float(ps[k - 1]),
            "precision": tp / k,
            "recall": tp / n_pos if n_pos else _NAN,
        }
    return out


# ---------------------------------------------------------------------------
# 3. Calibración
# ---------------------------------------------------------------------------
def brier(y, p) -> float:
    y, p = _as_arrays(y, p)
    return float(np.mean((p - y) ** 2))


def _bin_ids(p: np.ndarray, bins: int, binning: str) -> np.ndarray:
    if binning == "uniform":
        edges = np.linspace(0.0, 1.0, bins + 1)
    elif binning == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, bins + 1)))
    else:
        raise ValueError(f"binning desconocido: {binning!r}")
    return np.searchsorted(edges[1:-1], p, side="right")


def reliability_curve(y, p, bins: int = 10, binning: str = "quantile") -> dict:
    """Curva de confiabilidad: por cada bin no vacío, probabilidad media predicha,
    fracción de positivos y número de filas."""
    y, p = _as_arrays(y, p)
    ids = _bin_ids(p, bins, binning)
    nb = int(ids.max()) + 1
    count = np.bincount(ids, minlength=nb)
    keep = count > 0
    mean_pred = np.bincount(ids, weights=p, minlength=nb)[keep] / count[keep]
    frac_pos = np.bincount(ids, weights=y, minlength=nb)[keep] / count[keep]
    return {"mean_pred": mean_pred, "frac_pos": frac_pos, "count": count[keep]}


def ece(y, p, bins: int = 10, binning: str = "quantile") -> float:
    """Error de calibración esperado: promedio ponderado de |fracción de positivos - predicción media|."""
    y, p = _as_arrays(y, p)
    c = reliability_curve(y, p, bins, binning)
    return float(np.sum(c["count"] / len(y) * np.abs(c["frac_pos"] - c["mean_pred"])))


class Calibrator:
    """Calibrador monótono ajustado con dev. ``kind``: isotonic | platt | none."""

    def __init__(self, kind: str, params: dict | None = None):
        if kind not in ("isotonic", "platt", "none"):
            raise ValueError(f"kind desconocido: {kind!r}")
        self.kind = kind
        self.params = params or {}

    def predict(self, p) -> np.ndarray:
        p = np.asarray(p, dtype=float).ravel()
        if self.kind == "none":
            return p.copy()
        if self.kind == "isotonic":
            return np.interp(p, self.params["x"], self.params["y"])
        z = _logit(p)
        return 1.0 / (1.0 + np.exp(-(self.params["coef"] * z + self.params["intercept"])))

    def to_dict(self) -> dict:
        ser = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.params.items()}
        return {"kind": self.kind, "params": ser}

    @classmethod
    def from_dict(cls, d: dict) -> "Calibrator":
        params = {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in d["params"].items()}
        return cls(d["kind"], params)


def _logit(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def fit_calibrator(y_dev, p_dev, kind: str) -> Calibrator:
    """Ajusta un calibrador SOLO con dev. No cambia el ranking (es monótono)."""
    y, p = _as_arrays(y_dev, p_dev)
    if kind == "none":
        return Calibrator("none")
    if kind == "isotonic":
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        return Calibrator("isotonic", {"x": iso.X_thresholds_.copy(), "y": iso.y_thresholds_.copy()})
    if kind == "platt":
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p)[:, None], y)
        return Calibrator("platt", {"coef": float(lr.coef_[0, 0]), "intercept": float(lr.intercept_[0])})
    raise ValueError(f"kind desconocido: {kind!r}")


# ---------------------------------------------------------------------------
# 4. Incertidumbre: bootstrap por bloques (días)
# ---------------------------------------------------------------------------
def day_blocks(transaction_dt, seconds_per_day: int = 86400) -> np.ndarray:
    """Bloque = día relativo de la transacción (``TransactionDT // 86400``)."""
    return (np.asarray(transaction_dt) // seconds_per_day).astype(int)


def bootstrap_params(cfg) -> dict:
    """Parámetros del bootstrap leídos de la config (para pasar con ``**``)."""
    b = cfg["final_eval"]["bootstrap"]
    ci = cfg["final_eval"].get("primary_reading_rule", {}).get("ci_level", 0.95)
    return {"n": b["n"], "seed": b["seed"], "ci": ci}


class _WeightedAP:
    """PR-AUC (average precision) con pesos por fila y el orden precalculado.

    Con pesos 1 coincide con ``sklearn.metrics.average_precision_score``. Permite
    remuestrear por bloques como conteos enteros, sin reordenar en cada remuestreo.
    """

    def __init__(self, y: np.ndarray, p: np.ndarray):
        self.order = np.argsort(-p, kind="mergesort")
        ps = p[self.order]
        self.last = np.r_[np.flatnonzero(np.diff(ps) != 0), len(ps) - 1]
        self.ys = y[self.order].astype(float)

    def __call__(self, w: np.ndarray) -> float:
        w = w[self.order]
        tp = np.cumsum(w * self.ys)[self.last]
        fp = np.cumsum(w * (1.0 - self.ys))[self.last]
        if tp[-1] <= 0:
            return _NAN
        denom = tp + fp
        prec = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
        rec = tp / tp[-1]
        return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def _as_score_list(scores) -> list:
    arr = scores if isinstance(scores, (list, tuple)) else [scores]
    return [np.asarray(s, dtype=float).ravel() for s in arr]


def _point(metric, y, p) -> float:
    if metric == "pr_auc":
        return float(average_precision_score(y, p))
    return float(metric(y, p))


def _resample_counts(n_blocks: int, n: int, seed: int) -> np.ndarray:
    """Matriz (n, n_blocks) con las veces que sale cada bloque en cada remuestreo.
    Misma semilla => mismos remuestreos para cualquier comparación (emparejadas)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blocks, size=(n, n_blocks))
    return (idx[:, :, None] == np.arange(n_blocks)[None, None, :]).sum(axis=1).astype(np.int32)


def _boot_matrix(metric, y, scores, inv, counts) -> np.ndarray:
    n_res, n_blocks = counts.shape
    out = np.empty((n_res, len(scores)))
    if metric == "pr_auc":
        aps = [_WeightedAP(y, p) for p in scores]
        for r in range(n_res):
            w = counts[r][inv].astype(float)
            for j, ap in enumerate(aps):
                out[r, j] = ap(w)
    elif callable(metric):
        rows_by_block = [np.flatnonzero(inv == b) for b in range(n_blocks)]
        for r in range(n_res):
            sel = np.repeat(np.arange(n_blocks), counts[r])
            rows = np.concatenate([rows_by_block[b] for b in sel])
            for j, p in enumerate(scores):
                out[r, j] = metric(y[rows], p[rows])
    else:
        raise ValueError("metric debe ser 'pr_auc' o una función f(y, p)")
    return out


def _prepare(y, scores_list, blocks):
    y = np.asarray(y).astype(int).ravel()
    blocks = np.asarray(blocks).ravel()
    for s in scores_list:
        if s.shape != y.shape:
            raise ValueError("Cada vector de puntajes debe tener la misma longitud que y")
    if blocks.shape != y.shape:
        raise ValueError("blocks debe tener la misma longitud que y")
    _, inv = np.unique(blocks, return_inverse=True)
    return y, inv


def block_bootstrap(y, scores, blocks, metric="pr_auc", n: int = 1000, seed: int = 19, ci: float = 0.95) -> dict:
    """Intervalo de una métrica remuestreando BLOQUES (días) con reemplazo.

    ``scores`` es un vector o una lista de vectores (una por semilla); el estadístico es la
    media de la métrica entre semillas. ``metric``: ``'pr_auc'`` (rápido) o ``f(y, p)``.
    """
    sl = _as_score_list(scores)
    y, inv = _prepare(y, sl, blocks)
    counts = _resample_counts(int(inv.max()) + 1, n, seed)
    boot = _boot_matrix(metric, y, sl, inv, counts).mean(axis=1)
    per_seed = [_point(metric, y, p) for p in sl]
    a = (1 - ci) / 2
    return {
        "estimate": float(np.mean(per_seed)),
        "per_seed": per_seed,
        "ci_low": float(np.nanquantile(boot, a)),
        "ci_high": float(np.nanquantile(boot, 1 - a)),
        "ci_level": ci,
        "n": n,
    }


def paired_block_bootstrap_diff(y, scores_a, scores_b, blocks, metric="pr_auc",
                                n: int = 1000, seed: int = 19, ci: float = 0.95) -> dict:
    """Diferencia A - B de una métrica, emparejada por semilla y remuestreada por bloques.

    ``scores_a`` y ``scores_b`` son listas con un vector por semilla (en el mismo orden). Si una
    tiene un solo vector (p. ej. la logística, determinista) se repite para emparejar.

    Regla de lectura de las comparaciones primarias: se AFIRMA una diferencia solo si tiene el
    mismo signo en todas las semillas Y el intervalo de la diferencia media excluye 0 (del mismo
    lado). Si no, ``direction`` es ``None`` ("no se distingue").
    """
    la, lb = _as_score_list(scores_a), _as_score_list(scores_b)
    if len(la) == 1 and len(lb) > 1:
        la = la * len(lb)
    if len(lb) == 1 and len(la) > 1:
        lb = lb * len(la)
    if len(la) != len(lb):
        raise ValueError("Las listas de puntajes deben tener el mismo número de semillas")
    y, inv = _prepare(y, la + lb, blocks)
    counts = _resample_counts(int(inv.max()) + 1, n, seed)

    boot = _boot_matrix(metric, y, la, inv, counts).mean(axis=1) - _boot_matrix(metric, y, lb, inv, counts).mean(axis=1)
    per_seed = [_point(metric, y, pa) - _point(metric, y, pb) for pa, pb in zip(la, lb)]
    a = (1 - ci) / 2
    lo, hi = float(np.nanquantile(boot, a)), float(np.nanquantile(boot, 1 - a))

    if all(d > 0 for d in per_seed) and lo > 0:
        direction = "a>b"
    elif all(d < 0 for d in per_seed) and hi < 0:
        direction = "a<b"
    else:
        direction = None
    return {
        "diff": float(np.mean(per_seed)),
        "per_seed_diff": per_seed,
        "ci_low": lo,
        "ci_high": hi,
        "ci_level": ci,
        "n": n,
        "same_sign": all(d > 0 for d in per_seed) or all(d < 0 for d in per_seed),
        "excludes_zero": lo > 0 or hi < 0,
        "direction": direction,
        "affirmed": direction is not None,
    }


# ---------------------------------------------------------------------------
# 5. Congelación y guardia del test
# ---------------------------------------------------------------------------
def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_info(root: Path) -> dict:
    def run(*args):
        try:
            r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=10)
            return r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            return None
    status = run("status", "--porcelain")
    return {"git_commit": run("rev-parse", "HEAD"), "git_dirty": None if status is None else bool(status)}


def compute_freeze_hash(cfg, root=None) -> str:
    """Hash (sha256) de la config completa y de las configuraciones finales de las redes y de
    XGBoost. Se parsean como JSON, así que no dependen de saltos de línea (CRLF/LF)."""
    root = Path(root) if root else _project_root()
    h = hashlib.sha256()
    h.update(_canonical(cfg).encode("utf-8"))

    nn_path = root / cfg.get("paths", {}).get("nn_final_configs", "reports/nn_final_configs.json")
    if not nn_path.exists():
        raise FileNotFoundError(f"Falta {nn_path}: no se puede congelar sin las configuraciones de las redes")
    h.update(_canonical(_read_json(nn_path)).encode("utf-8"))

    xgb_rel = cfg.get("xgb_search", {}).get("final_config_file")
    xgb_path = root / xgb_rel if xgb_rel else None
    if xgb_path is not None and xgb_path.exists():
        h.update(_canonical(_read_json(xgb_path)).encode("utf-8"))
    else:
        h.update(b"xgb_final_config:absent")
    return h.hexdigest()


def _versions() -> dict:
    from importlib import metadata
    out = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pandas", "scikit-learn", "xgboost", "tensorflow", "keras"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def write_freeze(cfg, payload: dict, root=None) -> Path:
    """Escribe ``reports/freeze.json`` con el payload (umbrales, calibradores, comparaciones...)
    más el hash, las versiones y el commit. Se niega si el test ya se evaluó."""
    root = Path(root) if root else _project_root()
    lock = root / cfg["paths"]["test_lock"]
    if lock.exists():
        raise RuntimeError("El test ya se evaluó: no se puede volver a congelar (regla 3)")
    path = root / cfg["paths"]["freeze_file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        **payload,
        "config_hash": compute_freeze_hash(cfg, root),
        "created_at": _now(),
        "versions": _versions(),
        **_git_info(root),
    }
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def load_test_once(cfg, root=None, reevaluation_reason: str | None = None, loader=None):
    """ÚNICO punto de entrada al test.

    1. Exige ``freeze.json`` y que su hash coincida con la config y las configuraciones finales.
    2. Escribe ``test_lock.json`` ANTES de cargar nada.
    3. Se niega a ejecutarse de nuevo, salvo que se pase ``reevaluation_reason`` (regla 4: error
       de código, no un mal resultado); el motivo queda registrado en el candado.
    """
    root = Path(root) if root else _project_root()
    freeze_path = root / cfg["paths"]["freeze_file"]
    lock_path = root / cfg["paths"]["test_lock"]

    if not freeze_path.exists():
        raise FileNotFoundError(f"No existe {freeze_path}: primero hay que congelar (Acción 3)")
    expected = compute_freeze_hash(cfg, root)
    if _read_json(freeze_path).get("config_hash") != expected:
        raise RuntimeError("El hash de freeze.json no coincide con la config o las configuraciones finales: "
                           "algo cambió después de congelar")

    entry = {"timestamp": _now(), "freeze_hash": expected, **_git_info(root)}
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.exists():
        if not reevaluation_reason:
            raise RuntimeError(f"El test ya se evaluó (ver {lock_path}). Solo se repite por un error de "
                               "código, con reevaluation_reason documentado")
        lock = _read_json(lock_path)
        lock.setdefault("reevaluations", []).append({**entry, "reason": reevaluation_reason})
        lock_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        try:
            with open(lock_path, "x", encoding="utf-8") as f:
                json.dump({"first_load": entry}, f, indent=2, ensure_ascii=False)
        except FileExistsError:
            raise RuntimeError("El test ya se evaluó (candado creado en paralelo)") from None

    if loader is None:
        from src.preprocessing import load_split as loader
    return loader(cfg, "test")