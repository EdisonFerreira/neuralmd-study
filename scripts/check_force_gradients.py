"""Diagnostico: que partes de NeuralMD_Binding01 influyen en la posicion predicha.

Uso (desde NeuralMD/examples, entorno Geom3D activo):
    python check_force_gradients.py

Parte 1: hace UNA ventana de entrenamiento y mira que submodulos reciben gradiente,
         para tres configuraciones (Euler ventana 1 = por defecto, Euler ventana 2, RK4 ventana 1).
Parte 2: cuenta cuantas veces se evalua el modelo por fotograma en la simulacion (evaluate),
         usando los mismos tiempos que usa evaluate().
No entrena ni guarda nada.
"""
import argparse
import math
import os
import sys

import numpy as np
import torch
from torchdiffeq import odeint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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


def build_condition(batch):
    condition_ligand = (batch.ligand_x, batch.batch_ligand, batch.ligand_mass)
    condition_protein = (
        batch.protein_pos[batch.mask_n], batch.protein_pos[batch.mask_ca],
        batch.protein_pos[batch.mask_c], batch.protein_backbone_residue, batch.batch_residue)
    return condition_ligand + condition_protein


def gradient_report(model, batch, device, window, method, counter, end_idx=40):
    """Una ventana de entrenamiento, igual que train() del script principal."""
    start = end_idx - window
    t = torch.tensor([start, end_idx], dtype=torch.float32, device=device) / 100
    t = t - t[0]
    pos0 = batch.ligand_trajectory_pos[:, start, :].clone()
    vel0 = batch.ligand_trajectory_pos[:, start, :] - batch.ligand_trajectory_pos[:, start - 1, :]
    condition = build_condition(batch)

    model.train()
    model.zero_grad(set_to_none=True)
    _, vel0 = model.velocity_model(z=condition[0], pos=vel0, batch=condition[1])
    counter["n"] = 0
    _, pos_out = odeint(model, (vel0, pos0), t, condition=condition,
                        method=method, options={"step_size": 1.0 / 100})
    n_eval = counter["n"]
    target = batch.ligand_trajectory_pos[:, end_idx, :].clone()
    loss = torch.sqrt(torch.mean((target - pos_out[1]) ** 2))
    loss.backward()

    print("\n[{} | ventana {}]  evaluaciones del modelo: {}  |  perdida: {:.4f}".format(
        method, window, n_eval, float(loss)))
    for name in ("velocity_model", "ligand_model", "protein_model", "complex_model"):
        params = list(getattr(model, name).parameters())
        grads = [p.grad for p in params if p.grad is not None]
        total = math.sqrt(sum(float(g.norm()) ** 2 for g in grads))
        print("  {:15s} parametros con gradiente: {:3d}/{:3d}   norma: {:.3e}".format(
            name, len(grads), len(params), total))


def count_steps_like_evaluate(model, batch, device, counter):
    """Mismos tiempos que evaluate(): [i, i+1]/100 sin restar el inicio."""
    model.eval()
    condition = build_condition(batch)
    pos = batch.ligand_trajectory_pos[:, 79, :]
    vel = (batch.ligand_trajectory_pos[:, 79, :] - batch.ligand_trajectory_pos[:, 78, :])
    counts = []
    with torch.no_grad():
        _, vel = model.velocity_model(z=condition[0], pos=vel, batch=condition[1])
        for i in range(79, 99):
            t = torch.tensor([i, i + 1], dtype=torch.float32, device=device) / 100
            counter["n"] = 0
            odeint(model, (vel, pos), t, condition=condition,
                   method="euler", options={"step_size": 1.0 / 100})
            counts.append(counter["n"])
    return counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_data_dir", default="../data")
    p.add_argument("--dataset", default="MISATO_100")
    p.add_argument("--PDB_ID", default="3SNC")
    a = p.parse_args()

    args = make_args(a)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    dataset = DatasetMISATOSemiFlexibleSingleTrajectory(
        root=os.path.join(args.input_data_dir, args.dataset), PDB_ID=args.PDB_ID)
    loader = DataLoaderMISATO(dataset, batch_size=1, num_workers=0, shuffle=True)
    batch = next(iter(loader)).to(device)

    model = NeuralMD_Binding01(args).to(device)
    counter = {"n": 0}
    model.register_forward_hook(lambda mod, inp, out: counter.__setitem__("n", counter["n"] + 1))

    print("PARTE 1: gradiente por submodulo tras una ventana de entrenamiento")
    for method, window in (("euler", 1), ("euler", 2), ("rk4", 1)):
        gradient_report(model, batch, device, window, method, counter)

    print("\nPARTE 2: evaluaciones del modelo por fotograma en la simulacion (Euler, ventana 1)")
    counts = count_steps_like_evaluate(model, batch, device, counter)
    print("  por fotograma:", counts)
    print("  total: {} evaluaciones para {} fotogramas".format(sum(counts), len(counts)))


if __name__ == "__main__":
    main()
