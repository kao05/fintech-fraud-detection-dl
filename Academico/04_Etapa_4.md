# Qué se hará específicamente en la Etapa 4: Evaluación, interpretación y publicación

**Objetivo:** evaluar **una sola vez** en test los modelos y umbrales ya congelados, interpretar el resultado (costo, calibración, falsos negativos, importancia de variables) y dejar el proyecto publicado y reproducible: `README.md`, `docs/model_card.md` y `requirements.txt` con versiones fijas.

**La etapa está "lista" cuando:** `src/evaluate.py` (ampliado) y sus pruebas pasan; `notebooks/05_evaluation.ipynb` corre de principio a fin; el test se evaluó una sola vez (existen `reports/freeze.json`, `reports/test_lock.json` y `reports/test_results.csv` con todos los modelos); `docs/model_card.md` y `README.md` están completos; `requirements.txt` tiene versiones fijas; y alguien puede clonar el repositorio y reproducir el proyecto siguiendo el README, sin abrir los notebooks para entender qué se hizo.

**Cómo se trabaja:** acción por acción, empezando por la 0. Para cada código: en qué archivo y en qué parte del notebook va, qué se logra y por qué (según la Etapa 3 y el diseño de la evaluación). Quien lo corre pasa las salidas y se ajusta. Las acciones 0 a 3 **no tocan el test**: todo lo que pueda cambiar un modelo, un umbral o una configuración se decide antes de la Acción 4.

**Archivos que conviene adjuntar al empezar el chat:** este documento, `README.md`, `configs/default.yaml`, `reports/nn_final_configs.json`, `reports/tabla_comparativa_dev.md`, `src/evaluate.py`, `src/train.py`, `src/search.py`, `src/preprocessing.py` (para `load_split`) y `models/preprocessor_meta.json` (nombres de las 383 columnas y vocabularios).

---

## Lo más importante que deja la Etapa 3

1. **El protocolo sigue intacto y el test no se ha tocado.** Split temporal 70 / 15 / 15; todo el preprocesamiento se ajusta solo con train; los hiperparámetros, la época de parada y la estrategia de costo se eligieron con dev. En test: 88,581 transacciones, 3,083 fraudes (3.480%), piso de PR-AUC 0.0348, días relativos 152.2 a 183.0.
2. **La matriz de dev está completa:** 4 arquitecturas × 2 estrategias de costo × 3 semillas, más la logística y XGBoost (ver "Estado de partida"). Las configuraciones ganadoras y la ubicación de sus pesos y predicciones están en `reports/nn_final_configs.json`.
3. **El orden en dev es embeddings > regularizada > residual > convencional**, con rangos de semillas que no se solapan entre la convencional y las otras tres. La MLP con embeddings **empata con XGBoost en PR-AUC** (0.577 ± 0.021 frente a 0.565 ± 0.007) y en ROC-AUC (0.909 frente a 0.909), pero queda por delante en las métricas del punto de operación: recall a precisión 0.5 de 0.592 ± 0.017 frente a 0.548 ± 0.017, y costo mínimo relativo de 0.450 ± 0.006 frente a 0.479 ± 0.006.
4. **El ruido entre semillas es grande** (sd de PR-AUC de 0.003 a 0.021). Diferencias menores de ~0.02 no son concluyentes con 3 semillas. En la Etapa 4 eso se traduce en reglas de lectura fijadas de antemano (ver "Comparaciones primarias").
5. **La focal loss no aportó:** con pesos de clase el PR-AUC es igual o mayor en las cuatro arquitecturas (entre 0.011 y 0.023 más). La combinación ganadora fue γ = 1, α = 0.75, buscada solo con la mejor arquitectura.
6. **Hay una asimetría de esfuerzo que debe corregirse o declararse:** las redes recibieron una búsqueda de 20 configuraciones por arquitectura; XGBoost se usó con hiperparámetros fijos (profundidad 6, tasa 0.05) y solo se ajustó el número de árboles con early stopping. Una comparación honesta exige afinarlo con un presupuesto parecido antes de abrir el test (Acción 2).
7. **Dev es optimista.** Se usó para elegir entre unas 135 corridas y para parar el entrenamiento; la semilla 19 se usó además para elegir hiperparámetros. Con las semillas 69 y 79 el orden se mantiene, pero se espera que las cifras en test sean algo menores.
8. **No se guardaron los modelos de la logística ni de XGBoost**, solo sus predicciones en dev de una corrida. Hay que reajustarlos con train y los hiperparámetros ya fijados (Acción 3). Las redes sí tienen pesos guardados en `models/nn/`.
9. **Hay deriva y test no es un espejo de dev:** las categorías desconocidas de `id_31` pasan de 0.19% (train) a 0.25% (dev) y 9.33% (test); `id_30`, de 0.11% a 2.32% en test; 43 columnas (`V95` a `V137`) sin nulos en train sí los tienen en dev y test. Un umbral elegido en dev puede no conservar la precisión en test.
10. **Entorno de trabajo:** Windows, Python 3.12.2, entorno virtual `.DL`, PowerShell; TensorFlow 2.21.0, Keras 3.15.1, XGBoost 3.4.1, scikit-learn 1.9.1; solo CPU (Ryzen 5 7600X) con 6 hilos (`runtime.n_threads` en la config).

---

## Estado de partida (lo que ya existe)

- `configs/default.yaml` con semillas, split, columnas, preprocesamiento, desbalance, costos, `evaluation`, `baselines`, `runtime` y `nn` (arquitecturas, espacio de búsqueda y rejilla focal).
- `src/`: `data.py`, `split.py`, `preprocessing.py` (`Preprocessor`, `load_split`), `models.py` (cuatro arquitecturas y `build_model`), `train.py` (`compute_class_weights`, `make_inputs`, `train_model`, `focal_loss`), `search.py` (búsqueda y selección), `runtime.py` (`limit_threads`) y `evaluate.py` (primera versión: `pr_auc`, `roc_auc`, `confusion`, `precision_recall_f1`, `recall_at_precision`, `best_f1_threshold`, `expected_cost`, `min_cost_threshold`, `evaluate_scores`, `evaluate_and_log`, `log_result`, `save_predictions`, `paired_bootstrap_diff`).
- `tests/`: `test_no_leakage.py`, `test_evaluate.py`, `test_models.py`, `test_search.py` y `test_focal_loss.py`; la suite completa pasa.
- `notebooks/01_eda.ipynb` a `04_neural_networks.ipynb`. `reports/`: `results.csv` (baselines, ablaciones y todas las corridas de redes), `nn_final_configs.json`, `nn_architectures.md`, `tabla_comparativa_dev.csv` y `.md`, `preds/` (predicciones en dev, ignorada en git) y `figures/` con las figuras 01 a 25.
- `models/`: `preprocessor.joblib`, `preprocessor_meta.json` y `nn/` (pesos `.weights.h5` e historiales de todas las corridas).
- `data/processed/{train,dev,test}_{X,idx,y,meta}.parquet`. `meta` trae `TransactionID`, `TransactionDT` y `TransactionAmt` crudo.

Carga en una línea (el test **todavía no se carga**; solo se hará en la Acción 4):

```python
from src.data import load_config
from src.preprocessing import load_split

cfg = load_config()
tr, dv = load_split(cfg, "train"), load_split(cfg, "dev")
```

Resultados en dev (media ± desviación de 3 semillas; costo mín. relativo = costo mínimo con c_FN = 10, c_FP = 1 dividido entre el costo de no marcar nada):

| Modelo | Estrategia | PR-AUC | ROC-AUC | Recall @ precisión 0.5 | Costo mín. relativo |
|---|---|---|---|---|---|
| Sin información (piso) | — | 0.0343 | 0.500 | 0.000 | 1.000 |
| Regresión logística | pesos de clase | 0.450 | 0.860 | 0.408 | 0.561 |
| XGBoost | scale_pos_weight | 0.565 ± 0.007 | 0.909 ± 0.001 | 0.548 ± 0.017 | 0.479 ± 0.006 |
| MLP convencional | pesos de clase | 0.499 ± 0.007 | 0.862 ± 0.007 | 0.488 ± 0.019 | 0.528 ± 0.014 |
| MLP convencional | focal | 0.488 ± 0.020 | 0.868 ± 0.009 | 0.469 ± 0.025 | 0.540 ± 0.019 |
| MLP regularizada | pesos de clase | 0.537 ± 0.009 | 0.885 ± 0.000 | 0.517 ± 0.002 | 0.500 ± 0.007 |
| MLP regularizada | focal | 0.521 ± 0.012 | 0.885 ± 0.005 | 0.498 ± 0.005 | 0.518 ± 0.004 |
| MLP con embeddings | pesos de clase | 0.577 ± 0.021 | 0.909 ± 0.004 | 0.592 ± 0.017 | 0.450 ± 0.006 |
| MLP con embeddings | focal | 0.554 ± 0.007 | 0.890 ± 0.006 | 0.552 ± 0.015 | 0.478 ± 0.007 |
| Residual MLP | pesos de clase | 0.521 ± 0.003 | 0.864 ± 0.002 | 0.513 ± 0.001 | 0.503 ± 0.003 |
| Residual MLP | focal | 0.511 ± 0.008 | 0.866 ± 0.012 | 0.502 ± 0.001 | 0.519 ± 0.010 |

---

## Decisiones ya cerradas (no se reabren sin una razón)

| Parámetro | Valor | Dónde se decidió |
|---|---|---|
| Semillas | `[19, 69, 79]` | Etapa 2 |
| Costo | `c_FN = 10`, `c_FP = 1`, `target_precision = 0.5` | Etapa 2 |
| Métrica principal | PR-AUC | Etapas 2 y 3 |
| MLP convencional | 4 × 128, lr 0.003, lote 1024 | Etapa 3, Acción 8 |
| MLP regularizada | 512-512, Dropout 0.5, L2 1e-5, lr 0.003, lote 2048 | Etapa 3, Acción 8 |
| MLP con embeddings | 256-128-64-32, Dropout 0.4, L2 1e-5, embeddings de hasta 32 dim, lr 0.002, lote 2048 | Etapa 3, Acción 8 |
| Residual MLP | ancho 256, 3 bloques, Dropout 0.4, L2 1e-5, lr 0.001, lote 1024 | Etapa 3, Acción 8 |
| Focal loss | γ = 1, α = 0.75 | Etapa 3, Fase F |
| Logística | `C = 0.1`, pesos de clase | Etapa 3, Acción 3 |
| Variables | `X` completo de 383 columnas; no se descartan `drop_candidates` ni indicadores de nulo | Etapa 3, Acciones 4 y 5 |
| Autoencoder | No se hace | Decisión del equipo |
| Hilos de CPU | 6 | Etapa 3 |

---

## Hallazgos que gobiernan esta etapa

| Código | Hallazgo | Implicación |
|---|---|---|
| R1 | Embeddings empata con XGBoost en PR-AUC y ROC-AUC, pero lo supera en recall a precisión 0.5 y en costo (en dev) | Mirar las métricas del punto de operación, no solo PR-AUC, y decidirlo con reglas fijadas antes del test |
| R2 | Ruido entre semillas: sd de 0.003 a 0.021 | Se reportan 3 semillas y se afirma una mejora solo si se cumple la regla de lectura (dirección en las 3 semillas e intervalo que excluye 0) |
| R3 | Los pesos de clase igualan o superan a la focal en las cuatro arquitecturas | Se reportan ambas estrategias; la conclusión esperada es "la focal no aporta", sujeta al test |
| R4 | XGBoost no se afinó y las redes sí | Acción 2: búsqueda acotada de XGBoost en dev antes de abrir el test; si no se hace, se declara como limitación |
| R5 | Dev es optimista (selección sobre ~135 corridas y parada temprana) | Se espera una caída dev → test; se mide y se reporta (figura 26) |
| R6 | Deriva: `id_31` desconocido pasa de 0.25% (dev) a 9.33% (test) y hay nulos nuevos en `V95` a `V137` | El umbral fijo de dev puede romper la precisión: se compara umbral fijo contra tasa de alertas fija |
| R7 | Las redes se entrenan con pesos de clase o focal: sus salidas no son probabilidades calibradas | Calibración: medir el desajuste y recalibrar con un calibrador ajustado solo con dev |
| R8 | Hay un solo conjunto de test de 31 días | Intervalos por bootstrap de bloques de días, que respetan la correlación temporal mejor que remuestrear transacciones sueltas |
| R9 | `TransactionAmt` está en `meta` | Costo ponderado por importe y perfil de falsos negativos por tamaño de transacción |

---

## Reglas que no se rompen

1. **El test se evalúa una sola vez**, en la Acción 4. Antes se **congelan** los modelos, los umbrales y las reglas de lectura en `reports/freeze.json`. La función que carga el test escribe `reports/test_lock.json` **antes** de leerlo y se niega a ejecutarse de nuevo.
2. **Los umbrales y los calibradores se ajustan solo con dev**, por corrida (modelo × estrategia × semilla), y se aplican sin cambios al test.
3. **Después del test no se cambia nada:** ni modelos, ni umbrales, ni hiperparámetros, ni la lista de comparaciones. Los análisis posteriores (costo, calibración, falsos negativos) usan las **predicciones guardadas**, sin volver a predecir. Si el desempeño es peor que en dev, se reporta tal cual.
4. Si se descubre un **error de código** después de ver el test, se corrige, se documenta y se repite la evaluación como "reevaluación por error", con motivo registrado en `reports/test_lock.json`. Un mal resultado no es un error.
5. **Se reportan todos los modelos**, también los que quedan mal (por ejemplo, las variantes focal), con media ± desviación de las 3 semillas.
6. **Las comparaciones primarias y sus reglas de lectura se fijan antes del test** (sección siguiente). Todo lo demás se rotula como exploratorio.
7. La logística y XGBoost se reajustan **solo con train**, con los hiperparámetros ya fijados; las redes usan los pesos guardados. Ningún modelo se reentrena con train + dev.
8. Nada va escrito a mano en los notebooks: umbrales, costos, remuestreos y rutas salen de `configs/default.yaml` y de `reports/freeze.json`.
9. **Los datos no se redistribuyen.** `.gitignore` cubre `data/`, `models/`, `reports/preds*/` y credenciales de Kaggle; el README solo explica cómo descargarlos.
10. Si cambia cualquier cosa de `src/preprocessing.py` o de su configuración, se vuelven a correr los tests anti-fuga (`python -m pytest -q`).

---

## Comparaciones primarias fijadas antes del test

Métrica principal: PR-AUC en test. Una diferencia se **afirma** solo si (a) tiene el mismo signo en las 3 semillas emparejadas y (b) el intervalo del 95% por bootstrap de bloques de días de la diferencia media entre semillas excluye 0. Si no se cumple, se escribe "no se distingue". El resto de métricas acompaña pero no decide.

| ID | Comparación | Métricas | Hipótesis (de dev) |
|---|---|---|---|
| P1 | MLP regularizada, con embeddings y residual frente a la MLP convencional (pesos de clase) | PR-AUC, ROC-AUC | Las tres superan a la convencional |
| P2 | MLP con embeddings frente a XGBoost (afinado), pesos de clase | PR-AUC, ROC-AUC, recall en el punto de operación, costo relativo | Empate en PR-AUC; ventaja de la red en recall y costo |
| P3 | Pesos de clase frente a focal, por arquitectura | PR-AUC | Los pesos de clase igualan o superan a la focal |
| P4 | Cada red (pesos de clase) frente a la regresión logística | PR-AUC | Todas la superan |
| P5 | Caída dev → test por modelo | PR-AUC | Diagnóstico de deriva y de optimismo de dev; no es una hipótesis |

---

## Orden de la etapa

| # | Acción | Dónde | ¿Toca el test? |
|---|---|---|---|
| 0 | Configuración de evaluación | `configs/default.yaml` | No |
| 1 | Ampliar `src/evaluate.py` y sus pruebas | `src/evaluate.py`, `tests/` | No |
| 2 | XGBoost afinado (búsqueda acotada en dev) | `src/baselines.py`, `notebooks/03_baselines.ipynb` | No |
| 3 | Congelación: reajuste de baselines, predicciones en dev, umbrales | `notebooks/05_evaluation.ipynb` (Parte A) | No |
| 4 | **Evaluación única en test** | `notebooks/05_evaluation.ipynb` (Parte B) | **Sí (única vez)** |
| 5 | Resultados en test y comparaciones primarias | `notebooks/05_evaluation.ipynb` (Parte C) | Usa predicciones guardadas |
| 6 | Costo, tasa de alertas y sensibilidad | `notebooks/05_evaluation.ipynb` (Parte D) | Usa predicciones guardadas |
| 7 | Calibración | `notebooks/05_evaluation.ipynb` (Parte E) | Usa predicciones guardadas |
| 8 | Perfil de falsos negativos | `notebooks/05_evaluation.ipynb` (Parte F) | Usa predicciones guardadas |
| 9 | Importancia de variables | `notebooks/05_evaluation.ipynb` (Parte G) | No (se calcula en dev) |
| 10 | Figuras 26 a 31 y tablas finales | `notebooks/05_evaluation.ipynb`, `reports/` | No |
| 11 | Model card | `docs/model_card.md` | No |
| 12 | README final | `README.md` | No |
| 13 | `requirements.txt` y verificación final | repositorio | No |
| 14 | Guion de la presentación (opcional) | `docs/presentacion.md` | No |

Estimación de tiempo en CPU con 6 hilos: búsqueda de XGBoost, ~1 a 1.5 h; reajuste de baselines, ~15 min; evaluación única, menos de 10 min; importancia por permutación, ~30 min; el resto es redacción y figuras.

---

## Acciones

### Acción 0. Configuración de evaluación final

| Qué hacer | Dónde | Qué se logra | Por qué |
|---|---|---|---|
| Añadir las secciones de umbrales, bootstrap, costo, calibración, importancia y búsqueda de XGBoost; añadir las rutas nuevas | `configs/default.yaml` | Ningún umbral, tamaño de muestra ni espacio de búsqueda vive en una celda | Regla 8 |

Esqueleto propuesto (los valores marcados con `?` se deciden al implementar):

```yaml
paths:
  preds_test_dir: reports/preds_test      # predicciones en test (ignorado en git)
  freeze_file: reports/freeze.json
  test_lock: reports/test_lock.json
  baselines_dir: models/baselines         # logística y XGBoost reajustados (ignorado en git)

final_eval:
  thresholds:
    rules: [target_precision, min_cost, best_f1]   # se eligen en dev, por corrida
    primary: target_precision                       # regla del punto de operación principal
  bootstrap: {n: 1000, block: day, seed: 19}        # bloques de días en test
  cost:
    fn_fp_ratios: [2, 5, 10, 20, 50]                # sensibilidad de c_FN / c_FP
    amount_weighted: {fp_fixed: [1, 5]}             # ? FN cuesta el importe; FP, un costo fijo
  alert_budget: [0.005, 0.01, 0.02, 0.05]           # fracción de transacciones marcadas
  calibration: {bins: 10, binning: quantile, recalibrate: isotonic}   # ? isotonic | platt | none
  importance: {n_repeats: 5, dev_sample: 40000, shap_rows: 5000}      # ?
  analysis_seed_rule: median_dev_pr_auc             # semilla con PR-AUC de dev mediana

xgb_search:
  n_trials: 20          # ? presupuesto comparable al de las redes
  n_finalists: 3
  seed: 19
  space:                # ? punto de partida
    learning_rate: [0.02, 0.05, 0.1]
    max_depth: [4, 6, 8, 10]
    min_child_weight: [1, 5, 20]
    subsample: [0.6, 0.8, 1.0]
    colsample_bytree: [0.5, 0.7, 0.9]
    reg_lambda: [1, 5, 20]
```

### Acción 1. Ampliar `src/evaluate.py` y sus pruebas

| Qué hacer | Dónde | Qué se logra | Por qué |
|---|---|---|---|
| **Umbrales:** `choose_thresholds(y_dev, p_dev, cfg)` devuelve el umbral de cada regla (precisión objetivo, costo mínimo, mejor F1) usando solo dev. **Métricas en un umbral:** `metrics_at_threshold(y, p, thr, cfg, amounts=None)` (matriz de confusión, precisión, recall, F1, costo, costo relativo, tasa de alertas, costo ponderado por importe si hay `amounts`). **Presupuesto de alertas:** `topk_metrics(y, p, fracs)` (precisión y recall en el top k%) | `src/evaluate.py` | Un único código para elegir en dev y medir en test, con los mismos cálculos para todos los modelos | Regla 2. R6: comparar umbral fijo con tasa de alertas fija exige las dos formas de operar |
| **Calibración:** `brier(y, p)`, `ece(y, p, bins)`, `reliability_curve(y, p, bins)` y `fit_calibrator(y_dev, p_dev, kind)` (isotónica o Platt, solo con dev) | `src/evaluate.py` | Medir cuánto se desvían las salidas de una probabilidad real y corregirlo sin tocar el ranking | R7 |
| **Incertidumbre:** `block_bootstrap(y, scores, blocks, metric, n, seed)` y `paired_block_bootstrap_diff(y, scores_a, scores_b, blocks, n, seed)`, donde `blocks` es el día (`TransactionDT // 86400`) y los puntajes son listas (una por semilla emparejada) | `src/evaluate.py` | Intervalos de la diferencia media entre semillas emparejadas, respetando la correlación temporal | R8 y reglas de lectura de las comparaciones primarias |
| **Guardia del test:** `load_test_once(cfg)` verifica que exista `freeze.json` y que su hash coincida con la config y `nn_final_configs.json`; escribe el candado **antes** de cargar; falla si el candado ya existe | `src/evaluate.py` | Una garantía técnica de que el test se evalúa una sola vez | Regla 1 |
| **Pruebas:** umbrales que dependen solo de dev; el costo y las métricas en un umbral a mano; `topk_metrics` y `ece` en casos pequeños; bootstrap reproducible con la misma semilla; calibrador monótono; el candado impide la segunda carga; ningún archivo de `src/` ni de los notebooks 03 y 04 carga `"test"` | `tests/test_evaluate.py`, `tests/test_no_leakage.py` | Las funciones críticas quedan verificadas antes de abrir el test | Regla 10 |

Definiciones que se fijan aquí:

- El umbral de precisión objetivo es el menor umbral cuya precisión en dev es ≥ `target_precision`; si ninguno la alcanza, no hay umbral y se reporta.
- Los umbrales son **por corrida**: cada semilla de cada modelo tiene los suyos, calculados con su propia curva en dev.
- Todos los puntajes se comparan con `p >= thr`, como en la Etapa 3.

### Acción 2. XGBoost afinado (búsqueda acotada en dev)

| Qué hacer | Dónde | Qué se logra | Por qué |
|---|---|---|---|
| Crear `src/baselines.py` con `fit_logreg`, `fit_xgboost`, `sample_xgb_trials` y `run_xgb_search`, que reutilizan el patrón de `search.py`: 20 configuraciones aleatorias con `seeds[0]`, las 3 mejores repetidas con las otras semillas y se elige la de mejor media en dev. Cada corrida deja una fila en `results.csv` (`stage = baseline`, `variant = xgb_trial_XX`) | `src/baselines.py`, `notebooks/03_baselines.ipynb` (sección nueva) | XGBoost con un esfuerzo de ajuste parecido al de las redes; si mejora, el número a superar sube y se sabe antes del test | R4. El plan pide una "comparación honesta contra XGBoost" |
| Mantener `scale_pos_weight` de train y early stopping sobre dev para el número de árboles (se guarda `best_iter` por corrida) | `src/baselines.py` | Mismo tratamiento del desbalance y la misma regla de parada que en la Etapa 3 | Comparación justa |
| Registrar la configuración final de XGBoost en `reports/xgb_final_config.json` | `reports/` | Una fuente única para el reajuste de la Acción 3 | Regla 8 |

Notas: con 6 hilos cada corrida tarda ~2 min. Si no se hace esta acción, **se omite sin consecuencias técnicas** pero el README debe declarar que XGBoost no se afinó (es la decisión abierta 1).

### Acción 3. Congelación: reajuste de baselines, predicciones en dev y umbrales

| Qué hacer | Dónde | Qué se logra | Por qué |
|---|---|---|---|
| Reajustar con **solo train** la logística (`C = 0.1`) y XGBoost (3 semillas, configuración de la Acción 2, `n_estimators = best_iter + 1`, sin early stopping) y guardarlos en `models/baselines/` | `notebooks/05_evaluation.ipynb` (Parte A), `src/baselines.py` | Modelos que se pueden aplicar al test sin tocar dev | Hallazgo 8 de la Etapa 3: no se guardaron |
| Calcular las predicciones en **dev** de los 24 modelos de red (cargando pesos con `build_model` y la configuración de `nn_final_configs.json`), de la logística y de los 3 XGBoost | `notebooks/05_evaluation.ipynb` (Parte A) | Todo lo necesario para elegir umbrales sin test | Regla 2 |
| **Prueba de reproducción:** el PR-AUC de dev recalculado con los pesos cargados debe coincidir con el de `results.csv` (tolerancia 1e-4); en XGBoost, tolerancia mayor porque cambia el número de hilos | `notebooks/05_evaluation.ipynb` (Parte A) | Detecta pesos mal cargados o arquitecturas que no coinciden **antes** de gastar el test | El único intento sobre test debe estar libre de errores de carga |
| Elegir los umbrales de cada corrida con `choose_thresholds` y, si `recalibrate != none`, ajustar los calibradores con dev | `notebooks/05_evaluation.ipynb` (Parte A) | Todo el punto de operación queda fijado sin ver el test | Reglas 1 y 2 |
| Escribir `reports/freeze.json`: hash de la config, configuraciones finales, umbrales, calibradores, semillas, comparaciones primarias, versiones de Python y librerías, hash del commit | `reports/freeze.json` | Un registro auditable de lo que se decidió antes del test | Regla 1 |

### Acción 4. Evaluación única en test

| Qué hacer | Dónde | Qué se logra | Por qué |
|---|---|---|---|
| Llamar a `load_test_once(cfg)` (escribe el candado y carga `test_{X,idx,y,meta}`), comprobar que las columnas y su orden coinciden con las de train, y predecir con **todos** los modelos congelados (24 redes, logística y XGBoost × 3 semillas) | `notebooks/05_evaluation.ipynb` (Parte B) | El único contacto con el test, en una celda | Regla 1 |
| Guardar las predicciones en `reports/preds_test/` y las métricas en `reports/test_results.csv`: una fila por modelo × estrategia × semilla con PR-AUC, ROC-AUC, y para cada regla de umbral: umbral, precisión, recall, F1, costo, costo relativo, tasa de alertas, y Brier | `reports/preds_test/`, `reports/test_results.csv` | Todos los análisis posteriores salen de estos archivos, sin volver a predecir | Regla 3 |
| Verificar que no hay NaN ni infinitos en las predicciones y que las tasas de fraude de test coinciden con las esperadas (3.480%) | `notebooks/05_evaluation.ipynb` (Parte B) | Un chequeo básico de integridad | — |

Nota: cualquier error de código en esta celda se trata con la regla 4. No se vuelve a ejecutar "para ver si cambia".

### Acción 5. Resultados en test y comparaciones primarias

| Qué hacer | Dónde | Qué se logra | Por qué |
|---|---|---|---|
| **Tabla comparativa en test** con el mismo formato que la de dev (media ± desviación de 3 semillas) y una tabla **dev → test** con la caída de PR-AUC por modelo | `notebooks/05_evaluation.ipynb` (Parte C), `reports/tabla_comparativa_test.md` | La tabla del README y la medida del optimismo y la deriva | R5 |
| Evaluar P1 a P4 con `paired_block_bootstrap_diff` (1,000 remuestreos por bloques de días) y aplicar la regla de lectura fijada: misma dirección en las 3 semillas **y** intervalo que excluye 0 | `notebooks/05_evaluation.ipynb` (Parte C), `reports/comparaciones_primarias.csv` | Qué diferencias se pueden afirmar y cuáles no, sin decidirlo después de ver los números | R2 y R8 |
| Reportar la clasificación por métricas del punto de operación (recall y costo con los umbrales congelados) junto a PR-AUC | `notebooks/05_evaluation.ipynb` (Parte C) | Comprobar si la ventaja de embeddings sobre XGBoost en recall y costo (R1) se mantiene en test | R1 |

### Acción 6. Costo, tasa de alertas y sensibilidad

| Qué hacer | Dónde | Qué se logra | Por qué |
|---|---|---|---|
| **Costo en el umbral congelado** (`c_FN = 10`, `c_FP = 1`): costo relativo a no marcar nada y **arrepentimiento**, es decir, la diferencia con el mejor umbral posible en test (solo descriptivo, nunca se usa para elegir) | `notebooks/05_evaluation.ipynb` (Parte D) | Cuánto se pierde por usar el umbral de dev | R6 |
| **Umbral fijo frente a tasa de alertas fija:** comparar la precisión y el recall obtenidos al aplicar el umbral de dev con los obtenidos al marcar la misma fracción de transacciones que en dev | `notebooks/05_evaluation.ipynb` (Parte D) | Cuál de las dos formas de operar resiste mejor la deriva | R6 |
| **Sensibilidad de la razón c_FN / c_FP** (2, 5, 10, 20, 50): para cada razón se elige el umbral en dev y se mide el costo en test | `notebooks/05_evaluation.ipynb` (Parte D) | Si el ranking de modelos cambia con el supuesto de costo, que es un supuesto | Los costos 10:1 son un supuesto del equipo |
| **Costo ponderado por importe:** el falso negativo cuesta el importe de la transacción; el falso positivo, un costo fijo (1 o 5); reportar además el **porcentaje del importe fraudulento capturado** | `notebooks/05_evaluation.ipynb` (Parte D) | La métrica más cercana al negocio, usando `TransactionAmt` de `meta` | R9 |
| **Presupuesto de alertas:** precisión y recall en el top 0.5%, 1%, 2% y 5% de transacciones | `notebooks/05_evaluation.ipynb` (Parte D) | Cómo se comportan los modelos cuando un equipo solo puede revisar cierto número de alertas | Es la forma en que se opera la detección de fraude |

### Acción 7. Calibración

| Qué hacer | Dónde | Qué se logra | Por qué |
|---|---|---|---|
| Medir Brier, ECE y la curva de confiabilidad de cada modelo en test con las salidas crudas | `notebooks/05_evaluation.ipynb` (Parte E) | Cuánto se desvían de una probabilidad real los pesos de clase y la focal | R7 |
| Aplicar el calibrador ajustado en dev y repetir las medidas | `notebooks/05_evaluation.ipynb` (Parte E) | Cuánto mejora la calibración sin cambiar el ranking; se verifica que el PR-AUC casi no varíe | La calibración no debe confundirse con discriminación |

### Acción 8. Perfil de falsos negativos

| Qué hacer | Dónde | Qué se logra | Por qué |
|---|---|---|---|
| Elegir el **modelo de análisis** con la regla fijada: la semilla con PR-AUC de dev mediana, para la MLP con embeddings y para XGBoost | `notebooks/05_evaluation.ipynb` (Parte F) | Un criterio que no depende de ver el test | Regla 6 |
| Con el umbral congelado de precisión objetivo, comparar los **falsos negativos** con los **verdaderos positivos** por: importe (cuantiles de train), hora relativa (`(TransactionDT // 3600) % 24`), `has_identity`, `ProductCD`, tipo de tarjeta, patrones de nulos, categorías desconocidas (`id_31_idx == 0`) y semana del test | `notebooks/05_evaluation.ipynb` (Parte F), `reports/fn_profile.csv` | ¿Qué fraudes se escapan? Las columnas salen de `X`, `idx` y `meta` | Plan de la Etapa 4 |
| Cruzar los fraudes que pierde cada modelo con la **misma fracción de alertas**: los que pierden ambos, solo la red y solo XGBoost | `notebooks/05_evaluation.ipynb` (Parte F) | Si la red y XGBoost fallan en los mismos casos o son complementarios | Aporta a la comparación honesta |
| Distribución del puntaje de los falsos negativos frente al umbral | `notebooks/05_evaluation.ipynb` (Parte F) | Si son casos límite o fraudes que el modelo ve como claramente legítimos | Orienta las recomendaciones |

### Acción 9. Importancia de variables

| Qué hacer | Dónde | Qué se logra | Por qué |
|---|---|---|---|
| **Importancia por permutación agrupada** en **dev** (no en test, para no tocarlo más) de la MLP con embeddings y de XGBoost: caída de PR-AUC al permutar cada grupo (familias `C`, `D`, `M`, `V`, `id`, `card`, `addr`, `dist`, correos, dispositivo, indicadores de nulo, hora, importe, `has_identity`, `ProductCD`, y los índices de `idx` con sus variables de frecuencia asociadas), 5 repeticiones | `notebooks/05_evaluation.ipynb` (Parte G), `reports/feature_importance.csv` | Qué familias de variables sostienen cada modelo, sin que la correlación entre las `V` reparta la importancia | Las `V` son muy redundantes (hallazgo G2 del EDA) |
| Permutación individual de las 20 variables más importantes | `notebooks/05_evaluation.ipynb` (Parte G) | Detalle dentro de los grupos más importantes | — |
| **SHAP de XGBoost** (`TreeExplainer`, 5,000 filas de dev) para la forma del efecto de las variables principales | `notebooks/05_evaluation.ipynb` (Parte G) | Interpretación local y global del modelo de árboles | Plan: "SHAP o permutación" |
| Comparar el ranking de grupos entre la red y XGBoost (correlación de Spearman) | `notebooks/05_evaluation.ipynb` (Parte G) | ¿Ven lo mismo? Contrasta la hipótesis de que los embeddings aprovechan las categóricas de alta cardinalidad | F2 del EDA |

Notas: la importancia por permutación depende de la correlación entre variables y mide el efecto en el modelo, no causalidad. SHAP requiere instalar `shap`; para la red se usa solo permutación.

### Acción 10. Figuras y tablas finales

| Figura | Contenido | Para qué |
|---|---|---|
| `26_dev_vs_test_pr_auc.png` | PR-AUC en dev y en test por modelo, con las semillas | Deriva y optimismo de dev (P5) |
| `27_pr_curves_test.png` | Curvas precisión-recall en test, con los puntos de operación congelados de dev marcados | Cómo se mueve el punto de operación |
| `28_cost_and_alerts.png` | (a) costo relativo frente a la razón c_FN / c_FP; (b) recall frente a la fracción de alertas | Sensibilidad al supuesto de costo y presupuesto de revisión |
| `29_calibration.png` | Curvas de confiabilidad antes y después de recalibrar, con Brier | Calibración |
| `30_false_negative_profile.png` | Recall por segmento y solapamiento de fraudes perdidos entre red y XGBoost | Qué se escapa |
| `31_feature_importance.png` | Importancia agrupada de la red y de XGBoost, y SHAP de XGBoost | Interpretación |

Misma convención visual que las figuras 20 a 25: paleta apta para daltonismo, etiquetas en español, 200 dpi, fondo blanco. Las tablas finales (`tabla_comparativa_test.md`, `comparaciones_primarias.csv`) se generan desde los archivos de `reports/`, sin copiar números a mano.

### Acción 11. Model card

| Qué hacer | Dónde | Qué se logra | Por qué |
|---|---|---|---|
| Completar `docs/model_card.md` con: **detalles** del modelo y versión; **uso previsto** y fuera de alcance; **datos** (fuente, periodo, variables, tamaño de los splits); **protocolo** (split temporal, ajuste solo con train, selección en dev); **métricas** en test con intervalos; **desempeño por segmentos** (Acción 8); **calibración** y **costo** (Acciones 6 y 7); **limitaciones** y **riesgos**; **reproducibilidad** | `docs/model_card.md` | La ficha del modelo que usa quien no leyó el código | Plan de la Etapa 4 |

Limitaciones que deben aparecer: variables anonimizadas; deriva temporal y de categorías (`id_31`, versiones de navegador); `has_identity` como artefacto de recolección; hora relativa (no es la del reloj); precios recurrentes que pueden cambiar; ausencia de identificador de cliente (sin secuencias por usuario); solo comercio electrónico sin tarjeta presente; un único conjunto de datos y un único periodo de test; optimismo de dev; supuestos de costo. Riesgos: falsos positivos que afectan a clientes legítimos; sesgos no auditables por la anonimización; adaptación de los defraudadores al modelo; uso sin supervisión humana; uso de los datos fuera de la licencia de la competencia.

### Acción 12. README final

| Qué hacer | Dónde | Qué se logra | Por qué |
|---|---|---|---|
| Reescribir el `README.md` para que **cuente el proyecto sin abrir los notebooks**: resumen ejecutivo de 3 a 4 frases con la respuesta a la pregunta de investigación; problema; dataset; metodología (split temporal, protocolo anti-fuga, búsqueda, evaluación única); **tabla comparativa en test**; 2 o 3 gráficas clave (24, 27 y 31); conclusiones que respondan la pregunta y la hipótesis con las reglas de lectura; limitaciones; estructura del proyecto; y **cómo reproducir** con pasos exactos, desde clonar hasta ejecutar, con el tiempo aproximado de cada paso | `README.md` | Criterio de "lista" de la etapa | Plan de la Etapa 4 |
| Mover los resultados de dev a una sección "Resultados en validación" (se conservan: son la base de la selección) y actualizar el estado a "Etapas 1 a 4 completas" | `README.md` | Distinguir lo que se usó para elegir de lo que es la estimación final | Regla 3 |

### Acción 13. `requirements.txt` y verificación final

| Qué hacer | Dónde | Qué se logra | Por qué |
|---|---|---|---|
| Generar `requirements.txt` con versiones fijas (`pip freeze`) y revisar que no arrastre paquetes ajenos | `requirements.txt` | Un entorno reproducible | Plan de la Etapa 4 |
| Comprobar la instalación en un entorno nuevo: crear un venv vacío, `pip install -r requirements.txt` y correr `python -m pytest -q` | repositorio | Que las versiones fijas realmente instalan y las pruebas pasan | La reproducibilidad se verifica, no se supone |
| Revisión del repositorio: `.gitignore` (datos, modelos, predicciones y credenciales fuera), ningún archivo grande, rutas relativas, `git status` limpio y un commit etiquetado (`v1.0`) | repositorio | Un repositorio publicable | Regla 9 |
| Verificar que el README es consistente con los archivos de `reports/` (cifras de la tabla, nombres de figuras y rutas) | `README.md`, `reports/` | Que no haya números copiados a mano que difieran | Regla 8 |

### Acción 14 (opcional). Guion de la presentación

| Qué hacer | Dónde | Qué se logra | Por qué |
|---|---|---|---|
| Un guion de 10 a 12 diapositivas con el mensaje de cada una y la figura que la respalda: problema y costo; datos y deriva; protocolo anti-fuga; hallazgos del EDA que gobernaron decisiones; ablaciones (figura 20); arquitecturas; búsqueda (25); resultados en dev (24); resultados en test (26 y 27); costo y alertas (28); calibración (29); qué se escapa (30); qué ven los modelos (31); conclusiones, limitaciones y trabajo futuro | `docs/presentacion.md` | La presentación sale del mismo material que el README | Es el producto final del curso |

---

## Entregables de la etapa

| Archivo | Qué hacer |
|---|---|
| `configs/default.yaml` | Acción 0 |
| `src/evaluate.py` (ampliado) | Acción 1 |
| `tests/test_evaluate.py`, `tests/test_no_leakage.py` | Acción 1 (ampliados) |
| `src/baselines.py`, `notebooks/03_baselines.ipynb` (sección nueva), `reports/xgb_final_config.json` | Acción 2 |
| `notebooks/05_evaluation.ipynb` | Acciones 3 a 10 |
| `reports/freeze.json`, `reports/test_lock.json`, `reports/test_results.csv`, `reports/preds_test/` | Acciones 3 y 4 |
| `reports/tabla_comparativa_test.md`, `reports/comparaciones_primarias.csv`, `reports/fn_profile.csv`, `reports/feature_importance.csv` | Acciones 5, 8 y 9 |
| `reports/figures/` | `26_dev_vs_test_pr_auc.png`, `27_pr_curves_test.png`, `28_cost_and_alerts.png`, `29_calibration.png`, `30_false_negative_profile.png`, `31_feature_importance.png` |
| `docs/model_card.md` | Acción 11 |
| `README.md` | Acción 12 |
| `requirements.txt` | Acción 13 |
| `docs/presentacion.md` | Acción 14 (opcional) |

---

## Decisiones abiertas (se resuelven al implementar)

1. **Si se afina XGBoost antes del test (recomendado) y con qué presupuesto.** Si no se hace, se declara como limitación en el README y en la model card.
2. **Recalibración:** isotónica, Platt o ninguna.
3. **Regla primaria del umbral:** precisión objetivo 0.5 (por defecto) o costo mínimo.
4. **Supuestos del costo ponderado por importe:** valor del costo fijo del falso positivo (1 y 5 como punto de partida).
5. **Si se usa SHAP** (hay que instalar `shap`) y sobre cuántas filas.
6. **Si se evalúan ensambles** (promedio de las 3 semillas de la red, o red + XGBoost). Solo se admiten si se definen **antes** de la congelación y se rotulan como exploratorios.
7. **Si se reporta también el bootstrap sobre transacciones sueltas** además del de bloques de días.
8. **Formato de entrega final:** si se prepara el guion de la presentación (Acción 14) y si el README lleva una versión en inglés.

## Fuera de alcance en esta etapa

- Reentrenar o reajustar cualquier modelo después de ver el test, o elegir umbrales, calibradores o configuraciones con test.
- Reentrenar con train + dev.
- Búsquedas adicionales de hiperparámetros de las redes y el autoencoder.
- Modelos secuenciales (no hay identificador de cliente) y datos externos.
- Despliegue, API o monitoreo en producción.
- Análisis causal o conclusiones sobre el negocio real de una entidad financiera.
- Redistribuir los datos.