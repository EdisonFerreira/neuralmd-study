"""Mide la simulacion (evaluate) con y sin cache de la proteina, con un modelo ya entrenado.

Uso (desde NeuralMD/examples, con el entorno Geom3D activo y el parche aplicado):
    python bench_protein_cache.py --model_path out/model.pth

No entrena nada: carga los pesos guardados, corre la simulacion de 20 fotogramas
varias veces alternando "sin cache" y "con cache", y compara tiempos y resultados.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main_MISATO_single_traj_NeuralMD as m
from NeuralMD.datasets.MISATO import DatasetMISATOSemiFlexibleSingleTrajectory
from NeuralMD.dataloaders.dataloader_MISATO import DataLoaderMISATO
from models.NeuralMD_Binding01_2nd_ODE import NeuralMD_Binding01


def make_args(a):
    # Mismos valores por defecto que imprime el script principal.
    return argparse.Namespace(
        seed=42, device=0, batch_size=32, num_workers=0, loss="RMSE", epochs=0,
        optimizer="Adam", lr=1e-4, lr_scheduler="None", decay=0, print_every_epoch=1,
        output_model_dir="", input_data_dir=a.input_data_dir, dataset=a.dataset,
        PDB_ID=a.PDB_ID, train_end_split_idx=80, eval_train=True, verbose=False,
        NeuralMD_step_size=1, NeuralMD_scaling=100, NeuralMD_window_size=1,
        NeuralMD_velocity_refined_value_coefficient=0,
        NeuralMD_binding_model="NeuralMD_Binding01", ODE_method="euler",
        model_3d_ligand="FrameNet01", model_3d_protein="FrameNetProtein03",
        loss_pos_coefficient=1, use_MLP_velocity=True, emb_dim=128,
        FrameNet_cutoff=5, FrameNet_num_layers=4, FrameNet_complex_layer=1,
        FrameNet_num_radial=96, FrameNet_rbf_type="RBF_repredding_01",
        FrameNet_gamma=None, FrameNet_readout="mean",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="out/model.pth")
    p.add_argument("--input_data_dir", default="../data")
    p.add_argument("--dataset", default="MISATO_100")
    p.add_argument("--PDB_ID", default="3SNC")
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()

    args = make_args(a)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    dataset = DatasetMISATOSemiFlexibleSingleTrajectory(
        root=os.path.join(args.input_data_dir, args.dataset), PDB_ID=args.PDB_ID)
    loader = DataLoaderMISATO(dataset, batch_size=1, num_workers=0, shuffle=True)

    model = NeuralMD_Binding01(args).to(device)
    if not hasattr(model, "protein_cache_enabled"):
        sys.exit("Primero aplica el parche: python apply_cache_patch.py")
    state = torch.load(a.model_path, map_location=device)
    model.load_state_dict(state["binding_model"])
    model.eval()

    # evaluate() del script principal usa estas variables globales.
    m.args, m.device, m.binding_model = args, device, model
    m.train_end_split_idx = args.train_end_split_idx

    counter = {"n": 0}
    model.protein_model.register_forward_hook(
        lambda mod, inp, out: counter.__setitem__("n", counter["n"] + 1))

    def run(enabled):
        model.protein_cache_enabled = enabled
        model._protein_cache = None
        counter["n"] = 0
        t0 = time.time()
        out = m.evaluate(loader, return_trajectory=True)
        return time.time() - t0, counter["n"], out

    run(False)  # calentamiento
    times = {False: [], True: []}
    calls, outs = {}, {}
    for r in range(a.repeats):
        order = (False, True) if r % 2 == 0 else (True, False)
        for enabled in order:
            t, n, out = run(enabled)
            times[enabled].append(t)
            calls[enabled], outs[enabled] = n, out

    med = {k: float(np.median(v)) for k, v in times.items()}
    print()
    print("Llamadas reales a protein_model por evaluate: sin cache {}, con cache {}".format(
        calls[False], calls[True]))
    print("Tiempo de evaluate (mediana de {}): sin cache {:.2f} s, con cache {:.2f} s -> {:.2f}x".format(
        a.repeats, med[False], med[True], med[False] / med[True]))
    for k, name in ((False, "sin cache"), (True, "con cache")):
        print("  {}: {}".format(name, ", ".join("{:.2f}".format(x) for x in times[k])))

    off, on = outs[False], outs[True]
    print("MAE  sin/con cache: {:.6f} / {:.6f}".format(off[0], on[0]))
    print("RMSE sin/con cache: {:.6f} / {:.6f}".format(off[1], on[1]))
    diff = float(np.abs(off[8] - on[8]).max())
    print("Diferencia maxima en la trayectoria predicha: {:.3e} A".format(diff))
    if diff > 1e-3:
        print("AVISO: la diferencia es mayor de lo esperado; no uses la cache hasta revisarlo.")


if __name__ == "__main__":
    main()
