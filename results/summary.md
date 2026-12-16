# Resumen de mediciones

Generado por `make_figures.py`. Columna *fuente*: `log` = leido de `results/`, `json` = tomado de `data/measurements.json`.

Complejo 3SNC (MISATO_100), entrenamiento en los fotogramas 0-79, simulacion libre 79→99, semilla 42, CPU.

## Metricas de la simulacion libre (mejor valor de cada metrica)

| metodo | RMSE (Å) | Matching | Stability (%) | MAE (Å) | fuente |
|---|---:|---:|---:|---:|---|
| ligando quieto (sin entrenar) | 2.063 | 0.643 | 74.00 | 3.117 | json |
| Euler 25 ep | 1.861 | 1.017 | 61.96 | 2.810 | json |
| taylor1 25 ep | 1.856 | 0.920 | 51.30 | 2.796 | json |
| taylor2 25 ep | 1.879 | 0.761 | 65.26 | 2.829 | json |
| Euler 2 ep | 2.031 | 0.642 | 74.26 | 3.059 | json |
| taylor1 2 ep | 2.029 | — | — | — | json |
| taylor2 2 ep | 2.032 | — | — | — | json |

Matching: menor es mejor. Stability: mayor es mejor. Cada metrica se reporta en su mejor epoca, por lo que RMSE, Matching y Stability pueden venir de epocas distintas.

Mejora del RMSE respecto al ligando quieto: Euler 25 ep: 9.8%; taylor1 25 ep: 10.0%; taylor2 25 ep: 8.9%.

## Referencias sin entrenar (RMSE, Å)

| referencia | RMSE | fuente |
|---|---:|---|
| velocidad amortiguada (0.9/fotograma) | 2.827 | json |
| velocidad constante, media de 5 pasos | 3.806 | json |
| velocidad constante, 1 paso | 12.890 | json |

## Gradiente por submodulo (una ventana de entrenamiento, modelo sin entrenar)

| configuracion | evaluaciones | red de velocidad | red de fuerza (complejo) | fuerza / velocidad | fuente |
|---|---:|---:|---:|---:|---|
| Euler, ventana 1 (por defecto) | 2 | 1.75e-04 | 1.09e-11 | 6.2e-08 | json |
| Euler, ventana 2 | 3 | 2.66e-04 | 2.16e-06 | 8.1e-03 | json |
| RK4, ventana 1 | 8 | 1.75e-04 | 2.64e-06 | 1.5e-02 | json |

## Ingenieria

| medicion | valor | fuente |
|---|---|---|
| pasos de integracion en entrenamiento (78 ventanas) | 102 con la malla de torchdiffeq vs 78 exactos | json |
| evaluaciones en la simulacion (20 fotogramas) | 23 vs 20 exactas | json |
| tiempo de la simulacion | 8.68 s sin cache → 5.71 s con cache (1.52×) | json |
| llamadas a la rama de proteina | 23 → 1 | json |
| diferencia maxima de trayectoria con cache | 0.0e+00 Å | json |
| tiempo por epoca (CPU) | ≈85 s | json |

## Graficas

### RMSE por metodo

![RMSE por metodo](../figures/fig_rmse_summary.png)

### Error por fotograma

![Error por fotograma](../figures/fig_per_frame_error.png)

### Gradiente por submodulo

![Gradiente por submodulo](../figures/fig_grad_norms.png)

### Pasos espurios y cache de proteina

![Pasos espurios y cache de proteina](../figures/fig_engineering.png)

