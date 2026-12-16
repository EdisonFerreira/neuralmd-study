#!/bin/bash
# Entrenamientos largos comparables. Uso (desde NeuralMD/examples):
#   nohup bash run_long.sh > long.out 2>&1 &
# Cada corrida: 25 epochs, misma semilla. Registra long_<metodo>.log y guarda en out_long_<metodo>/
EPOCHS=${EPOCHS:-25}
for m in euler taylor1 taylor2; do
  mkdir -p out_long_$m
  python main_MISATO_single_traj_NeuralMD.py --dataset MISATO_100 --input_data_dir ../data --PDB_ID 3SNC \
    --epochs $EPOCHS --print_every_epoch 1 --output_model_dir ./out_long_$m \
    --NeuralMD_binding_model NeuralMD_Binding01 --ODE_method $m > long_$m.log 2>&1
done
echo terminado
