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