# Deep Learning-Based Financial Transaction Fraud Detection: A Comparative Study of Neural Network Architectures

> **Estado:** Etapa 1 (EDA) completa · Etapa 2 (preparación y protocolo) completa · Etapa 3 (modelado, resultados en dev) completa · Etapa 4 (evaluación en test y publicación) pendiente

## Problema

Una fracción muy pequeña de las transacciones es fraudulenta, pero cada una es costosa; al mismo tiempo, bloquear transacciones legítimas daña la experiencia del cliente.

## Objetivo

Desarrollar y evaluar redes neuronales profundas que clasifiquen transacciones financieras como legítimas o fraudulentas, comparando arquitecturas y estrategias de entrenamiento bajo desbalance de clases.

## Pregunta de investigación

¿En qué medida las arquitecturas MLP regularizadas y residuales mejoran la detección de fraude frente a una MLP convencional, considerando el desbalance de clases y el compromiso entre detectar fraude y generar falsas alertas?

## Hipótesis

Las arquitecturas con mayor capacidad de representación y mecanismos de regularización capturan mejor las relaciones no lineales entre las características transaccionales y mejoran la detección frente a una MLP básica.

## Dataset

- **Fuente:** competencia [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) (Kaggle). Los datos **no se redistribuyen**: se descargan desde Kaggle (ver `data/README.md`).
- **Archivos usados:** `train_transaction.csv` y `train_identity.csv`, unidos por `TransactionID` (el conjunto de test no tiene etiquetas).
- **Forma:** 590,540 transacciones × 434 columnas originales (más `has_identity`, derivada).
- **Objetivo:** `isFraud`, con 3.5% de fraude (20,663 casos), ratio 27.6 : 1.
- **Periodo:** ~182 días, con tiempo relativo en `TransactionDT` (segundos).
- **Variables:** anonimizadas, por familias (`C`, `D`, `M`, `V`, `id`, `card`, `addr`, correos, dispositivo). Solo el 24.4% de las transacciones tiene registro de identidad.

## Hallazgos clave del EDA

| Hallazgo | Implicación para el protocolo |
|---|---|
| Desbalance de 27.6 : 1 | PR-AUC como métrica principal (piso ≈ 0.035); pesos de clase o focal loss; sin sobremuestreo en dev/test |
| La tasa de fraude cambia con el tiempo (~2-3% al inicio, ~4-5% después) | Split temporal obligatorio; la deriva se documenta como limitación |
| El 24.4% tiene identidad y su fraude es 7.85% vs 2.09% sin ella | `has_identity` se conserva; los nulos de `id`/`device` son en gran parte estructurales |
| Solo hay 69 patrones distintos de nulos | Indicadores de nulo por patrón, no por columna (65 tras exigir al menos 50 filas por patrón en train) |
| La señal categórica está en variables de alta cardinalidad (`card1`, `DeviceInfo`, `id_31`, correos) | Embeddings (red) y codificación por frecuencia (baselines) |
| Las `V` son muy redundantes (1,443 pares con \|r\| > 0.9) y la señal individual es moderada (\|Spearman\| máx ≈ 0.40) | Filtro de redundancia y modelos no lineales |
| La hora relativa del día separa bien el fraude (pico ~10.6% en la hora 7, mínimo ~2.3%) | Hora derivada con codificación cíclica |
| El nulo no equivale a 0 (en `D7`, fraude 2.70% si falta vs 21.16% si vale 0) | Ningún nulo se imputa sin su indicador |
| Algunos precios recurrentes tienen tasas muy distintas de la base (57.95 → 0.38%, 150.00 → 6.71%) | Variables derivadas del importe exacto (`amt_cents`, `amt_freq`, `amt_price_point`) |

<p align="center">
  <img src="reports/figures/04_class_balance.png" width="48%" alt="Balance de clases">
  <img src="reports/figures/06_temporal_evolution.png" width="48%" alt="Evolución temporal del fraude">
</p>
<p align="center">
  <img src="reports/figures/07_fraud_rate_by_hour.png" width="60%" alt="Tasa de fraude por hora">
</p>

## Protocolo experimental y preparación de los datos

### Split temporal

Las transacciones se ordenan por `TransactionDT` y se cortan **por valor de tiempo** (no por posición de fila), de modo que un empate de tiempo nunca queda repartido entre dos conjuntos. Dev y test simulan el futuro: se entrena con el pasado y se evalúa con lo posterior.

| Split | Filas | Fraudes | Tasa de fraude | Piso de PR-AUC | Días relativos |
|---|---|---|---|---|---|
| train | 413,378 | 14,538 | 3.517% | 0.0352 | 1.0 - 120.8 |
| dev | 88,581 | 3,042 | 3.434% | 0.0343 | 120.8 - 152.2 |
| test | 88,581 | 3,083 | 3.480% | 0.0348 | 152.2 - 183.0 |

El piso de PR-AUC es el valor de un clasificador sin información (igual a la tasa de fraude): todo modelo debe superarlo con claridad.

<p align="center">
  <img src="reports/figures/17_split_timeline.png" width="60%" alt="Tasa de fraude diaria por split temporal">
</p>

### Pipeline de preprocesamiento

Todo estadístico (medianas, medias, desviaciones, vocabularios, frecuencias, patrones de nulos, correlaciones) se calcula **solo con train** y se aplica a dev y test. El pipeline completo vive en la clase `Preprocessor` (`src/preprocessing.py`), se ajusta una vez y se guarda.

| Paso | Qué hace | Columnas |
|---|---|---|
| Datos de partida | Tabla unida con `has_identity` | 435 |
| Limpieza y derivadas | Se descartan `TransactionID`, `TransactionDT` crudo, el importe crudo y el objetivo; se derivan hora cíclica (`hour_sin`, `hour_cos`), `amt_log` y `amt_cents` | 435 |
| Indicadores de nulo | Uno por patrón de ausencia, antes de imputar | + 65 |
| Imputación | Mediana de train en numéricas; categoría `missing` en categóricas | sin NaN |
| Codificación | One-hot para baja cardinalidad; frecuencia e índice entero (para embeddings) para alta cardinalidad; importe exacto como `amt_freq` y `amt_price_point` | 98 (+ 13 índices) |
| Colas y escalado | `log1p` en 326 columnas muy asimétricas, estandarización con estadísticos de train, recorte de \|z\| a 10 | 411 numéricas |
| Filtro de redundancia | Se elimina una de cada par con \|r\| > 0.95 (se conserva la más asociada con el fraude) | 561 → **383** |

La matriz final tiene **383 columnas** (`X`) más **13 índices enteros** para las capas de embeddings (`idx`). El importe crudo se guarda aparte (`meta`) para el análisis de costo de la Etapa 4. No se remuestrea ningún conjunto: el desbalance se trata en el entrenamiento con pesos de clase (en train: 27.4 : 1, pesos 0.518 y 14.217) o focal loss.

<p align="center">
  <img src="reports/figures/18_fraud_rate_by_split.png" width="48%" alt="Tamaño y tasa de fraude por split">
  <img src="reports/figures/19_corr_filter_threshold.png" width="48%" alt="Columnas eliminadas según el umbral de correlación">
</p>

### Verificación anti-fuga

`tests/test_no_leakage.py` comprueba con datos sintéticos (13 pruebas, unos 4 segundos): orden temporal estricto entre splits, IDs disjuntos, empates de tiempo sin repartir, estadísticos iguales a los de train, dev escalado con la media y desviación de train, que `transform` no modifica nada de lo aprendido, categorías nuevas en el índice "desconocido", sin NaN ni infinitos y mismas columnas en los tres splits.

## Metodología

- **Split temporal 70 / 15 / 15** (train / dev / test), ordenado por `TransactionDT`. El test se usa **una sola vez**, al final.
- **Preprocesamiento ajustado solo con train** y aplicado a dev y test (medianas, escalado, vocabularios de categóricas, patrones de nulos).
- **Selección de modelo y umbral en dev**, nunca en test.
- **Costo asimétrico:** pesos de clase (y/o focal loss) durante el entrenamiento; el umbral se elige según costo esperado (`c_FN = 10`, `c_FP = 1`, supuestos ajustables en `configs/default.yaml`) y una precisión objetivo de 0.5.
- **Reproducibilidad:** semillas `[19, 69, 79]`; la búsqueda de hiperparámetros usa la primera y la configuración final se repite con las tres (media ± desviación).
- **Todo parámetro** (semillas, fracciones del split, umbrales, costos, hiperparámetros) sale de `configs/default.yaml`.
- **Búsqueda de hiperparámetros:** aleatoria, con 20 configuraciones por arquitectura (profundidad, ancho, Dropout, L2, tasa de aprendizaje, tamaño de lote y dimensión de los embeddings) con pesos de clase y la semilla 19. Las 3 mejores de cada arquitectura se repiten con las semillas 69 y 79 y gana la de mejor media. Para la focal loss se probó una rejilla de γ × α (20 combinaciones) con la mejor arquitectura y la ganadora se aplicó a las cuatro. En total, unas 135 corridas, todas registradas en `reports/results.csv`.

## Modelos

| Grupo | Modelo | Componentes |
|---|---|---|
| Baselines | Regresión logística, XGBoost | Número a superar |
| Redes | 1. MLP convencional | Dense + ReLU, inicialización He, entropía cruzada binaria, Adam |
| | 2. MLP regularizada | L2, Dropout, Batch Normalization, Early Stopping |
| | 3. MLP con embeddings | Embeddings para categóricas de alta cardinalidad |
| | 4. Residual MLP | Bloques densos, Batch Normalization, ReLU, conexiones residuales |
| Opcional | Autoencoder | Si alcanza el tiempo |

---

**Configuraciones finales (elegidas en dev):**

| Modelo | Configuración |
|---|---|
| MLP convencional | 4 capas de 128 unidades, ReLU, inicialización He; tasa de aprendizaje 0.003; lote 1024 |
| MLP regularizada | 512-512; Dropout 0.5; L2 1e-5; Batch Normalization; tasa 0.003; lote 2048 |
| MLP con embeddings | 256-128-64-32; Dropout 0.4; L2 1e-5; Batch Normalization; embeddings de hasta 32 dimensiones; tasa 0.002; lote 2048 |
| Residual MLP | ancho 256, 3 bloques residuales; Dropout 0.4; L2 1e-5; Batch Normalization; tasa 0.001; lote 1024 |
| Focal loss (común) | γ = 1, α = 0.75 |

## Métricas

1. PR-AUC (principal)
2. ROC-AUC
3. Precision y recall
4. F1
5. Recall a precisión fija (precisión objetivo 0.5)
6. Matriz de confusión
7. Costo esperado
8. Calibración (Brier y curva de confiabilidad)

## Resultados en validación

Todas las cifras son en **dev** (88,581 transacciones, 3,042 fraudes; piso de PR-AUC 0.0343): sirven para comparar y elegir modelos, no son la estimación final. La evaluación única en test se hace en la Etapa 4.

| Modelo | Estrategia de costo | PR-AUC | ROC-AUC | Recall @ precisión 0.5 | Costo mín. relativo | Semillas |
|---|---|---|---|---|---|---|
| Sin información (piso) | — | 0.0343 | 0.500 | 0.000 | 1.000 | — |
| Regresión logística | pesos de clase | 0.450 | 0.860 | 0.408 | 0.561 | 1 (determinista) |
| XGBoost | scale_pos_weight | 0.565 ± 0.007 | 0.909 ± 0.001 | 0.548 ± 0.017 | 0.479 ± 0.006 | 3 |
| MLP convencional | pesos de clase | 0.499 ± 0.007 | 0.862 ± 0.007 | 0.488 ± 0.019 | 0.528 ± 0.014 | 3 |
| MLP convencional | focal loss | 0.488 ± 0.020 | 0.868 ± 0.009 | 0.469 ± 0.025 | 0.540 ± 0.019 | 3 |
| MLP regularizada | pesos de clase | 0.537 ± 0.009 | 0.885 ± 0.000 | 0.517 ± 0.002 | 0.500 ± 0.007 | 3 |
| MLP regularizada | focal loss | 0.521 ± 0.012 | 0.885 ± 0.005 | 0.498 ± 0.005 | 0.518 ± 0.004 | 3 |
| MLP con embeddings | pesos de clase | 0.577 ± 0.021 | 0.909 ± 0.004 | 0.592 ± 0.017 | 0.450 ± 0.006 | 3 |
| MLP con embeddings | focal loss | 0.554 ± 0.007 | 0.890 ± 0.006 | 0.552 ± 0.015 | 0.478 ± 0.007 | 3 |
| Residual MLP | pesos de clase | 0.521 ± 0.003 | 0.864 ± 0.002 | 0.513 ± 0.001 | 0.503 ± 0.003 | 3 |
| Residual MLP | focal loss | 0.511 ± 0.008 | 0.866 ± 0.012 | 0.502 ± 0.001 | 0.519 ± 0.010 | 3 |

Dev: 88,581 transacciones, 3,042 fraudes. Redes y XGBoost: media ± desviación de las semillas [19, 69, 79]. Costo mín. relativo = costo esperado mínimo en dev (c_FN=10, c_FP=1) dividido entre el costo de no marcar nada (menor es mejor).

<p align="center">
  <img src="reports/figures/24_comparacion_modelos_dev.png" width="85%" alt="PR-AUC en dev por modelo">
</p>
<p align="center">
  <img src="reports/figures/21_pr_curves_dev.png" width="95%" alt="Curvas precisión-recall en dev">
</p>

### Lectura de los resultados

1. **Todos los modelos superan el piso con amplio margen.** La regresión logística alcanza un PR-AUC de 0.450 (13 veces el piso) y hasta la MLP convencional la supera (0.499 ± 0.007).
2. **Regularizar, usar embeddings y añadir conexiones residuales mejora a la MLP convencional.** Las tres arquitecturas la superan en todas las semillas, sin solapamiento de rangos: embeddings 0.577 ± 0.021, regularizada 0.537 ± 0.009 y residual 0.521 ± 0.003. El orden es embeddings > regularizada > residual > convencional. La hipótesis del proyecto se sostiene en dev, con un matiz: la mayor capacidad por sí sola no explica la mejora, porque la residual (la más grande) queda por debajo de la regularizada.
3. **Solo la MLP con embeddings alcanza a XGBoost** (0.577 ± 0.021 frente a 0.565 ± 0.007). La diferencia es menor que la variabilidad entre semillas de la red, por lo que no se puede afirmar que lo supere; las otras tres redes quedan por debajo de XGBoost en todas las semillas. La MLP con embeddings también obtiene el mejor ROC-AUC (0.909), el mayor recall a precisión 0.5 (0.592) y el menor costo mínimo relativo (0.450).
4. **La focal loss no aportó ventaja.** Con pesos de clase el PR-AUC es igual o mayor en las cuatro arquitecturas (entre 0.011 y 0.023 más), por lo que se prefiere la estrategia más simple.
5. **El orden se mantiene sin la semilla usada para elegir.** Con las semillas 69 y 79, que no intervinieron en la selección de hiperparámetros, el PR-AUC es 0.503 (convencional), 0.533 (regularizada), 0.575 (embeddings) y 0.522 (residual), frente a ≈ 0.57 de XGBoost.

## Estructura del proyecto

```
fintech-fraud-detection/
├── README.md
├── requirements.txt         # pendiente (versiones fijas al terminar)
├── pytest.ini               # permite importar src desde las pruebas
├── .gitignore               # data/, models/, modelos pesados
├── configs/default.yaml     # semillas, fracciones del split, hiperparámetros, costos
├── data/
│   ├── README.md            # cómo descargar los datos
│   ├── raw/                 # ignorado
│   └── processed/           # Parquet (train/dev/test: X, idx, y, meta), ignorado
├── models/                  # preprocesador ajustado y pesos de las redes, ignorado
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing_split.ipynb
│   ├── 03_baselines.ipynb
│   ├── 04_neural_networks.ipynb
│   └── 05_evaluation.ipynb
├── `src/`: `data.py`, `split.py`, `preprocessing.py`, `models.py`, `train.py`, `search.py`, `runtime.py` y `evaluate.py`
├── tests/test_no_leakage.py # max(t_train) < min(t_dev) < min(t_test), sin fugas
├── reports/                 # figures/, results.csv
└── docs/model_card.md
```

Estado de `src/`: `data.py`, `split.py` y `preprocessing.py` completos; `train.py` con los pesos de clase (el entrenamiento llega en la Etapa 3); `models.py` y `evaluate.py` pendientes.

## Cómo reproducir

1. Clonar el repositorio y crear el entorno (`requirements.txt` pendiente; hasta entonces: pandas, pyarrow, numpy, scipy, scikit-learn, matplotlib, seaborn, pyyaml, joblib, pytest, jupyter).
2. Descargar los datos de Kaggle y colocarlos en `data/raw/` (ver `data/README.md`).
3. Ejecutar los notebooks en orden: `01_eda.ipynb` y `02_preprocessing_split.ipynb` generan `data/processed/` y `models/preprocessor.joblib`; después `03` a `05`.
4. Verificar el protocolo: `python -m pytest tests/test_no_leakage.py -v`.
5. En cualquier notebook, cargar los datos ya procesados en una línea:

```python
from src.data import load_config
from src.preprocessing import load_split

cfg = load_config()
train = load_split(cfg, "train")   # {'X', 'idx', 'y', 'meta'}
```

## Limitaciones

- Variables anonimizadas: la interpretabilidad de las `V`, `C`, `D` y `M` es limitada.
- Deriva temporal: el comportamiento del fraude cambia (la tasa diaria oscila entre ~2% y ~5%), así que el desempeño en test puede diferir del de dev.
- Deriva de categorías: las versiones de navegador y sistema operativo cambian con el tiempo (en test, el 9.33% de las filas tiene un `id_31` que train no vio, frente a 0.19% en train).
- Valores faltantes que cambian con el tiempo: 43 columnas (`V95` a `V137`) no tienen nulos en train y sí en dev y test (0.27% y 0.08% de las filas); se imputan con la mediana de train sin indicador.
- `TransactionDT` es un tiempo relativo: la "hora" derivada no es la hora real del reloj. El dataset no trae un identificador de cliente explícito, por lo que no se modelan secuencias por usuario (descarta una arquitectura LSTM en este alcance).
- `has_identity` es un artefacto de recolección (el 24.4% de las transacciones tiene registro de identidad): puede no existir en otro entorno.
- Los precios recurrentes (`amt_freq`, `amt_price_point`) pueden cambiar con el tiempo, y el 19% de las filas tiene una tarjeta (`card1`) poco frecuente que cae en la categoría "desconocido".
- Solo comercio electrónico sin tarjeta presente.
- Ruido entre semillas: la desviación del PR-AUC en dev va de 0.003 a 0.021 según el modelo, así que diferencias menores de ~0.02 no son concluyentes con 3 semillas.
- Selección en dev: los hiperparámetros, la época de parada, la arquitectura y la estrategia de costo se eligieron con dev, por lo que sus cifras son algo optimistas; la semilla usada en la búsqueda (19) introduce un sesgo pequeño.
- Focal loss: (γ, α) se buscaron solo con la mejor arquitectura y se aplicaron a las demás, y las arquitecturas se afinaron con pesos de clase; la comparación favorece a esta última estrategia.
- La búsqueda es acotada (20 configuraciones por arquitectura sobre valores discretos) y las ablaciones de imputación (con 0 y NaN nativos) no se realizaron. No se incluyó un autoencoder.
