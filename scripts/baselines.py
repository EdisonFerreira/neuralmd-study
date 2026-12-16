"""Lineas de referencia SIN entrenar, con las mismas metricas y los mismos 20 fotogramas (80..99).

Uso (desde NeuralMD/examples, entorno Geom3D):
    python baselines.py                                   # solo referencias
    python baselines.py --npz out/trajectory.npz out_taylor1/trajectory.npz out_taylor2/trajectory.npz

Referencias:
  quieto       : el ligando se queda en el fotograma 79
  vel_const    : sigue con la velocidad del ultimo paso (p79 - p78)
  vel_const_5  : sigue con la velocidad media de los ultimos 5 pasos (p79 - p74)/5
  vel_amort    : vel_const_5 con amortiguacion 0.9 por fotograma (frena poco a poco)
Con --npz anade las predicciones guardadas de modelos ya entrenados.
"""
import argparse, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from NeuralMD.datasets.MISATO import DatasetMISATOSemiFlexibleSingleTrajectory
from NeuralMD.dataloaders.dataloader_MISATO import DataLoaderMISATO
from NeuralMD.evaluation import get_matching_list, get_stability_list


def metrics(target, pred, batch):
    """target, pred: [20, atomos, 3] (tensores CPU). Misma definicion que evaluate()."""
    rmse = (pred - target).pow(2).sum(-1).sqrt().mean().item()
    mae = (pred - target).abs().sum(-1).mean().item()
    match = float(np.mean([float(x) for x in get_matching_list(target, pred, batch)]))
    stab = float(np.mean(get_stability_list(target, pred, batch)))
    per_frame = (pred - target).pow(2).sum(-1).sqrt().mean(-1).numpy()
    return mae, rmse, match, stab, per_frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_data_dir", default="../data")
    p.add_argument("--dataset", default="MISATO_100")
    p.add_argument("--PDB_ID", default="3SNC")
    p.add_argument("--npz", nargs="*", default=[])
    p.add_argument("--csv_prefix", default="", help="si se da, guarda <prefijo>_metrics.csv y <prefijo>_per_frame.csv")
    a = p.parse_args()

    ds = DatasetMISATOSemiFlexibleSingleTrajectory(root=os.path.join(a.input_data_dir, a.dataset), PDB_ID=a.PDB_ID)
    batch = next(iter(DataLoaderMISATO(ds, batch_size=1, num_workers=0, shuffle=False))).cpu()
    traj = batch.ligand_trajectory_pos            # [atomos, 100, 3]
    bl = batch.batch_ligand
    target = traj[:, 80:, :].transpose(0, 1).contiguous()   # [20, atomos, 3]
    k = torch.arange(1, 21, dtype=torch.float32).view(-1, 1, 1)

    p79 = traj[:, 79, :].unsqueeze(0)
    v1 = (traj[:, 79, :] - traj[:, 78, :]).unsqueeze(0)
    v5 = ((traj[:, 79, :] - traj[:, 74, :]) / 5).unsqueeze(0)
    damp = 0.9
    cum = torch.cumsum(damp ** k, dim=0)                   # sum_{j=1..k} 0.9^j

    rows = {
        "quieto": p79.expand_as(target),
        "vel_const": p79 + k * v1,
        "vel_const_5": p79 + k * v5,
        "vel_amort": p79 + cum * v5,
    }
    for path in a.npz:
        pred = torch.from_numpy(np.load(path)["ligand_trajectory_pred_list"]).float()
        tgt_saved = torch.from_numpy(np.load(path)["ligand_trajectory_target_list"]).float()
        if pred.shape != target.shape or float((tgt_saved - target).abs().max()) > 1e-3:
            print("AVISO: {} no coincide con el objetivo cargado; se omite.".format(path)); continue
        rows["modelo: " + path] = pred

    print("{:42s} {:>8s} {:>8s} {:>9s} {:>10s}".format("", "MAE", "RMSE", "Matching", "Stability"))
    frames = {}
    table = []
    for name, pred in rows.items():
        mae, rmse, match, stab, pf = metrics(target, pred, bl)
        frames[name] = pf
        table.append((name, mae, rmse, match, stab))
        print("{:42s} {:8.4f} {:8.4f} {:9.4f} {:10.3f}".format(name, mae, rmse, match, stab))
    print("\nRMSD medio por fotograma (A), fotogramas 80, 85, 90, 95, 99:")
    for name, pf in frames.items():
        print("  {:40s} {}".format(name, np.round(pf[[0, 5, 10, 15, 19]], 2)))

    if a.csv_prefix:
        import csv
        os.makedirs(os.path.dirname(os.path.abspath(a.csv_prefix)), exist_ok=True)
        with open(a.csv_prefix + "_metrics.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "MAE", "RMSE", "Matching", "Stability"])
            for row in table:
                w.writerow([row[0]] + ["%.5f" % x for x in row[1:]])
        with open(a.csv_prefix + "_per_frame.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame"] + list(frames))
            for i in range(target.shape[0]):
                w.writerow([80 + i] + ["%.5f" % frames[n][i] for n in frames])
        print("CSV guardados con prefijo", a.csv_prefix)


if __name__ == "__main__":
    main()
