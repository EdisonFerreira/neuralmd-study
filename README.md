# NeuralMD study: force learning and time integration on a CPU

**In English, in short.** A reproduction and analysis of NeuralMD (Liu *et al.*, Nat. Commun. 17, 1049, 2026; original code: [chao1224/NeuralMD](https://github.com/chao1224/NeuralMD)) on one MISATO protein–ligand complex (3SNC), run on a laptop CPU. This repository holds **my patches, scripts, logs and figures only**. It does not contain the NeuralMD code, which belongs to its authors and declares no license; `setup_and_run.sh` clones it and applies the patches.

Main findings (one complex, one seed, one CPU):
- With explicit Euler and a one-frame window, the position loss does not depend on the force, so the force networks get about 6×10⁻⁸ of the velocity network's gradient.
- Float32 rounding of the time grid adds spurious solver steps (+31 % model evaluations in training, +15 % in rollouts); an exact grid removes them.
- An exact cache of the fixed-receptor branch speeds up rollouts 1.52× (8.68 s → 5.71 s) with identical trajectories.
- After 25 epochs, all integrators beat a frozen-ligand baseline by 9–10 % in RMSE, while the structural metrics (Matching, Stability) get worse. A second-order Taylor propagator shows no measurable gain over Euler.
- GROMACS was not run; the comparison with it is conceptual.

English figures: `python scripts/make_figures_en.py` (needs only matplotlib). The rest of this README is in Spanish.

**License.** The scripts and patches in this repository are released under the MIT License (see `LICENSE`).

---

# NeuralMD: aprendizaje de la fuerza e integración temporal

Estudio de reproducción y mejora de **NeuralMD** (Liu *et al.*, *Nature Communications* **17**, 1049, 2026; código original: [chao1224/NeuralMD](https://github.com/chao1224/NeuralMD)) sobre un complejo proteína–ligando de MISATO (3SNC, 39 átomos de ligando), en una CPU de portátil.

**Autor:** Edison Ferreira · Universidad Distrital Francisco José de Caldas

El trabajo prueba el modelo, mide dónde se va el tiempo y qué parte de la red aprende, y ensaya tres cambios: una malla temporal exacta, una caché de la rama de proteína y un propagador de Taylor (órdenes 1 y 2). Las referencias son las trayectorias de MD de MISATO; GROMACS aparece solo como línea base conceptual (**no se ejecutó**).

## Resultados

| | |
|---|---|
| Con Euler y ventana 1 la pérdida **no depende de la fuerza** | la red de fuerza recibe un gradiente 6×10⁻⁸ veces el de la red de velocidad |
| Malla temporal exacta | −24 % de evaluaciones (se eliminan pasos espurios de redondeo en float32) |
| Caché de la rama de proteína | simulación 1.52× más rápida (8.68 s → 5.71 s), trayectoria idéntica (diferencia máxima 0 Å) |
| Entrenamiento de 25 épocas | los tres integradores bajan el RMSE un 9–10 % respecto al ligando quieto (1.856–1.879 Å frente a 2.063 Å) |
| Propagador de Taylor | **sin ganancia medible sobre Euler** a 25 épocas |
| Validez estructural | Matching y Stability **empeoran** respecto al ligando quieto (0.643 y 74.0 %) |

Alcance: un complejo, una semilla, una CPU. Diferencias de 0.1–0.3 % están dentro de la variación entre corridas.

### RMSE de la simulación libre (fotogramas 80–99)

![RMSE por método](figures/fig_rmse_summary.png)

| método | RMSE (Å) | Matching ↓ | Stability (%) ↑ | MAE (Å) |
|---|---:|---:|---:|---:|
| ligando quieto (sin entrenar) | 2.063 | 0.643 | 74.00 | 3.117 |
| Euler, 25 épocas | 1.861 | 1.017 | 61.96 | 2.810 |
| taylor1, 25 épocas | **1.856** | 0.920 | 51.30 | 2.796 |
| taylor2, 25 épocas | 1.879 | 0.761 | 65.26 | 2.829 |
| Euler, 2 épocas | 2.031 | 0.642 | 74.26 | 3.059 |

Cada métrica está en su mejor época, así que RMSE, Matching y Stability pueden venir de épocas distintas. Las tablas completas, con la fuente de cada número (`log` o `json`), están en [`results/summary.md`](results/summary.md).

### Quién recibe gradiente

![Gradiente por submódulo](figures/fig_grad_norms.png)

Con Euler y ventana 1, la posición predicha depende solo de la velocidad inicial; la fuerza solo cambia la velocidad final, que la pérdida descarta. Con el propagador de Taylor de orden 2, `x₁ = x₀ + h v₀ + ½ h² a₀`, la fuerza entra en la posición.

### Ingeniería: pasos espurios y caché

![Pasos espurios y caché](figures/fig_engineering.png)

### Error por fotograma

![Error por fotograma](figures/fig_per_frame_error.png)

### Gráficas del informe (corrida de Euler, 2 épocas)

![RMSD de predicción y desplazamiento de la referencia](figures/report/rmsd_en.png)

<p>
<img src="figures/report/viz_f88.png" width="48%" alt="Ligando, fotograma 88">
<img src="figures/report/viz_f99.png" width="48%" alt="Ligando, fotograma 99">
</p>

Azul: ligando de la MD de referencia; rojo: predicción. Las versiones interactivas (3D) se generan con `scripts/visualize_complex.py` en `results/visualization/complejo.html`.

> **Curvas de entrenamiento de las corridas de 25 épocas** (`figures/fig_training_curves.png`), **error por fotograma de cada modelo, RMSD de referencia y ligando en el bolsillo** (`fig_per_frame_error.png`, `fig_rmsd_reference.png`, `fig_ligand_frames.png`): `make_figures.py` las crea a partir de `results/logs/` y `results/runs/*/trajectory.npz` (ver «Regenerar las gráficas»). Las figuras de arriba que no dependen de esos archivos ya están incluidas.

## Estructura

```
setup_and_run.sh         reproduce todo (clona NeuralMD, aplica parches, entrena, mide, dibuja)
make_figures.py          gráficas y tablas a partir de logs y trayectorias (solo numpy + matplotlib)
patches/                 apply_rmseloss_patch.py, apply_cache_patch.py, apply_taylor2_patch.py
scripts/                 check_force_gradients.py, bench_protein_cache.py, baselines.py,
                         visualize_complex.py, run_long.sh, sanitize_logs.sh
data/measurements.json   todos los números medidos (respaldo de make_figures.py)
results/logs/            logs de cada corrida
results/runs/<corrida>/  trajectory.npz de cada corrida (los .pth no se suben)
results/summary.md       tablas de mediciones con las gráficas incrustadas
figures/                 gráficas (figures/report/: las del informe)
docs/                    póster (A0) y artículo en inglés
```

## Regenerar las gráficas

No necesita PyTorch ni los datos de MISATO:

```bash
pip install numpy matplotlib
python make_figures.py
git add -A && git commit -m "Gráficas y tablas" && git push
```

Lee lo que haya en `results/` y completa con `data/measurements.json` lo que falte; `results/summary.md` dice de dónde salió cada número.

## Reproducir el estudio

### Entorno (el usado aquí)

macOS Intel, CPU, conda env `Geom3D`: Python 3.9, PyTorch 2.2.0, NumPy 1.26.4 (`numpy<2`), networkx, scikit-learn, RDKit (conda-forge), torch_geometric y `torchdiffeq` (clon local en `~/torchdiffeq`). Los datos `MISATO_100` se leen de `NeuralMD/data/` (`--input_data_dir ../data` desde `examples/`); consulta el README de NeuralMD para obtenerlos.

```bash
conda activate Geom3D
bash setup_and_run.sh --quick     # ≈20 min: sin las corridas largas
bash setup_and_run.sh             # ≈2.5 h: con 3 × 25 épocas (≈85 s por época)
```

El script: clona NeuralMD y crea la rama `mejora` si no existen, copia los scripts, aplica los tres parches, ejecuta el diagnóstico de gradientes, las corridas de 2 y 25 épocas (`euler`, `taylor1`, `taylor2`, semilla 42), el benchmark de la caché y las líneas base, quita tu ruta personal de los logs y llama a `make_figures.py`. Es reanudable: salta los pasos cuyo log ya terminó (`--force` para repetirlos). Variables: `NEURALMD_DIR`, `DATA_DIR`.

### Qué cambia cada parche

| parche | efecto |
|---|---|
| `apply_rmseloss_patch.py` | PyTorch 2.2 no tiene `nn.RMSELoss`; define la clase |
| `apply_cache_patch.py` | guarda la representación de la proteína (fija) y la reutiliza solo en `eval()` y sin gradientes; se invalida si cambian pesos o entradas; se apaga con `NEURALMD_PROTEIN_CACHE=0` |
| `apply_taylor2_patch.py` | añade `--ODE_method taylor1` (Euler con malla exacta) y `taylor2` (`x += h v + ½h² a`, `v += h a`) |

Los parches están pensados para el código original de NeuralMD y son idempotentes. Este repositorio no incluye el código de NeuralMD: solo los parches que se le aplican.

### Pasos sueltos

```bash
cd NeuralMD/examples
python check_force_gradients.py                    # gradiente por submódulo y pasos espurios
python main_MISATO_single_traj_NeuralMD.py --dataset MISATO_100 --input_data_dir ../data --PDB_ID 3SNC \
  --epochs 25 --print_every_epoch 1 --output_model_dir ./out_long_taylor2 \
  --NeuralMD_binding_model NeuralMD_Binding01 --ODE_method taylor2     # la carpeta de salida debe existir
python bench_protein_cache.py --model_path out/model.pth
python baselines.py --npz out/trajectory.npz --csv_prefix ../results/baselines
python visualize_complex.py --npz out/trajectory.npz --out viz_3SNC     # pip install plotly
```

## Limitaciones conocidas

- Un complejo, una semilla, una CPU; los tiempos dependen de la máquina.
- GROMACS no se ejecutó; la cifra de ≥10³× frente a GROMACS es la que reporta el artículo original.
- El método de la energía `F = −∇E_θ` (velocity-Verlet) no está implementado.
- `--no_eval_train` falla en el script original (desempaque de 5 contra 6 valores, hacia la línea 367); no se corrigió y no afecta a las corridas de este estudio.
- La carpeta de `--output_model_dir` debe existir antes de entrenar.

## Documentos

- [`docs/Poster_NeuralMD_EFR.pdf`](docs/Poster_NeuralMD_EFR.pdf) — póster A0
- [`docs/Article_NeuralMD.pdf`](docs/Article_NeuralMD.pdf) — artículo (inglés)

## Referencias

1. S. Liu, W. Du, H. Xu *et al.*, *A multi-grained symmetric differential equation model for learning protein–ligand binding dynamics*, Nat. Commun. **17**, 1049 (2026).
2. M. Siebenmorgen *et al.*, MISATO, Nat. Comput. Sci. (2024).
3. M. J. Abraham *et al.*, GROMACS, SoftwareX **1–2**, 19 (2015).
