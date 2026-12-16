#!/usr/bin/env bash
# Reproduce todo el estudio en tu maquina y regenera graficas y tablas.
#
#   conda activate Geom3D            # entorno con torch 2.2, torch_geometric, torchdiffeq, rdkit (ver README)
#   bash setup_and_run.sh            # completo (~2.5 h en CPU por las corridas de 25 epocas)
#   bash setup_and_run.sh --quick    # sin las corridas largas (~20 min)
#
# Opciones:  --quick | --long-epochs N | --force | --no-figures
# Variables: NEURALMD_DIR (por defecto ~/NeuralMD)   DATA_DIR (por defecto $NEURALMD_DIR/data)
#
# Es reanudable: un paso cuyo log ya termino bien se salta (usa --force para repetirlo).
set -euo pipefail

STUDY="$(cd "$(dirname "$0")" && pwd)"
NMD="${NEURALMD_DIR:-$HOME/NeuralMD}"
EX="$NMD/examples"
DATA="${DATA_DIR:-$NMD/data}"
LOGS="$STUDY/results/logs"
RUNS="$STUDY/results/runs"
LONG_EPOCHS=25; QUICK=0; FORCE=0; FIGS=1

while [ $# -gt 0 ]; do
  case "$1" in
    --quick) QUICK=1 ;;
    --force) FORCE=1 ;;
    --no-figures) FIGS=0 ;;
    --long-epochs) LONG_EPOCHS="$2"; shift ;;
    -h|--help) sed -n 2,13p "$0"; exit 0 ;;
    *) echo "Opcion desconocida: $1"; exit 1 ;;
  esac
  shift
done

say() { printf '\n==> %s\n' "$*"; }
finished() { [ "$FORCE" = 0 ] && grep -q "^best RMSE" "$1" 2>/dev/null; }

# ---------------------------------------------------------------- 1. comprobaciones
say "Comprobando el entorno de Python"
python - <<'PY' || { echo "
Falta alguna dependencia. Activa el entorno Geom3D (ver README, seccion 'Entorno')."; exit 1; }
import importlib
for m in ("torch", "torch_geometric", "torchdiffeq", "rdkit", "numpy"):
    importlib.import_module(m)
import torch, numpy
print("torch", torch.__version__, "| numpy", numpy.__version__)
assert numpy.__version__.startswith("1."), "numpy 2 no es compatible con torch 2.2: pip install 'numpy<2'"
PY

# ---------------------------------------------------------------- 2. codigo de NeuralMD
if [ ! -d "$NMD/.git" ]; then
  say "Clonando NeuralMD en $NMD"
  git clone https://github.com/chao1224/NeuralMD.git "$NMD"
fi
cd "$NMD"
git checkout mejora 2>/dev/null || git checkout -b mejora
[ -d "$DATA/MISATO_100" ] || { echo "No encuentro $DATA/MISATO_100. Descarga los datos como indica el README de NeuralMD y vuelve a ejecutar (o define DATA_DIR)."; exit 1; }

say "Copiando scripts y aplicando parches (idempotentes)"
cp "$STUDY"/scripts/*.py "$STUDY"/scripts/run_long.sh "$STUDY"/patches/*.py "$EX"/
cd "$EX"
python apply_rmseloss_patch.py
python apply_cache_patch.py
python apply_taylor2_patch.py

mkdir -p "$LOGS" "$RUNS"

COMMON=(--dataset MISATO_100 --input_data_dir "$DATA" --PDB_ID 3SNC --print_every_epoch 1 --NeuralMD_binding_model NeuralMD_Binding01)
train() {   # train <log> <carpeta> <epocas> <metodo>
  local log="$LOGS/$1.log"
  if finished "$log"; then echo "  (ya hecho: $1)"; return; fi
  mkdir -p "$RUNS/$2"
  say "Entrenando $1: metodo=$4, $3 epocas"
  python main_MISATO_single_traj_NeuralMD.py "${COMMON[@]}" --epochs "$3" --output_model_dir "$RUNS/$2" --ODE_method "$4" > "$log" 2>&1 \
    || { echo "FALLO el entrenamiento $1. Ultimas lineas de $log:"; tail -n 25 "$log"; exit 1; }
  grep "^best RMSE" "$log" || { echo "ATENCION: $log no termina con 'best RMSE'; revisa el log."; }
}

# ---------------------------------------------------------------- 3. mediciones
say "Gradiente por submodulo y pasos espurios"
python check_force_gradients.py --input_data_dir "$DATA" 2>&1 | tee "$LOGS/grad.log" | tail -n 12

train original out 2 euler
train taylor1 out_taylor1 2 taylor1
train taylor2 out_taylor2 2 taylor2

say "Cache de la proteina (benchmark)"
python bench_protein_cache.py --model_path "$RUNS/out/model.pth" --input_data_dir "$DATA" 2>&1 | tee "$LOGS/bench.log" | tail -n 8

if [ "$QUICK" = 0 ]; then
  train long_euler out_long_euler "$LONG_EPOCHS" euler
  train long_taylor1 out_long_taylor1 "$LONG_EPOCHS" taylor1
  train long_taylor2 out_long_taylor2 "$LONG_EPOCHS" taylor2
fi

say "Lineas de referencia sin entrenar"
NPZ=()
for d in out out_taylor1 out_taylor2 out_long_euler out_long_taylor1 out_long_taylor2; do
  [ -f "$RUNS/$d/trajectory.npz" ] && NPZ+=("$RUNS/$d/trajectory.npz")
done
python baselines.py --input_data_dir "$DATA" --npz ${NPZ[@]+"${NPZ[@]}"} --csv_prefix "$STUDY/results/baselines" 2>&1 | tee "$LOGS/baselines.log" | tail -n 20

say "Visualizacion 3D del complejo (opcional)"
python -c "import plotly" 2>/dev/null \
  && python visualize_complex.py --npz "$RUNS/out/trajectory.npz" --out "$STUDY/results/visualization" \
  || echo "  plotly no esta instalado (pip install plotly); se omite."

# ---------------------------------------------------------------- 4. limpieza y graficas
cd "$STUDY"
say "Quitando rutas personales de los logs"
bash scripts/sanitize_logs.sh

if [ "$FIGS" = 1 ]; then
  say "Generando graficas y tablas"
  python make_figures.py || echo "Si falta matplotlib: pip install matplotlib"
fi

say "Listo. Revisa results/summary.md y figures/, y despues:  git add -A && git commit -m 'Resultados' && git push"
