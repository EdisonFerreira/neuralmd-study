#!/usr/bin/env python3
"""Genera todas las graficas y tablas del estudio a partir de los logs y trayectorias.

Uso (desde la raiz del repositorio; solo necesita numpy y matplotlib, no PyTorch):
    pip install numpy matplotlib
    python make_figures.py

Lee, si existen:
    results/logs/{original,taylor1,taylor2,long_euler,long_taylor1,long_taylor2,grad,bench}.log
    results/runs/{out,out_taylor1,out_taylor2,out_long_euler,out_long_taylor1,out_long_taylor2}/trajectory.npz
    results/baselines_metrics.csv, results/baselines_per_frame.csv   (los escribe scripts/baselines.py --csv_prefix)
Lo que falte se toma de data/measurements.json (valores medidos en este trabajo) y la
tabla results/summary.md indica, fila por fila, de donde salio cada numero ("log" o "json").

Escribe:
    figures/fig_*.png      graficas
    results/summary.md     tablas de mediciones con las graficas incrustadas
"""
import argparse
import csv
import json
import os
import re

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
NUM = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"

C = {"euler": "#7c68c4", "taylor1": "#2a9d8f", "taylor2": "#d98e04",
     "frozen": "#444444", "ref": "#9a9a9a", "real": "#1f5fbf", "pred": "#d62728"}

# (clave, log, carpeta de salida, etiqueta, metodo)
LONG = [("euler_25", "long_euler", "out_long_euler", "Euler 25 ep", "euler"),
        ("taylor1_25", "long_taylor1", "out_long_taylor1", "taylor1 25 ep", "taylor1"),
        ("taylor2_25", "long_taylor2", "out_long_taylor2", "taylor2 25 ep", "taylor2")]
SHORT = [("euler_2", "original", "out", "Euler 2 ep", "euler"),
         ("taylor1_2", "taylor1", "out_taylor1", "taylor1 2 ep", "taylor1"),
         ("taylor2_2", "taylor2", "out_taylor2", "taylor2 2 ep", "taylor2")]
METRICS = ["RMSE", "Matching", "Stability", "MAE"]


# ------------------------------------------------------------------ lectura de logs
def parse_train_log(path):
    """Devuelve {'initial': {...}, 'epochs': [{epoch, RMSE, ...}], 'best': {...}, 'fps': x}."""
    txt = open(path, errors="replace").read()
    out = {"initial": {}, "epochs": [], "best": {}, "fps": None}
    parts = re.split(r"^epoch\s+(\d+)\s*$", txt, flags=re.M)
    for key in ("MAE", "RMSE", "Matching", "Stability"):
        m = re.search(r"^%s test:\s*%s" % (key, NUM), parts[0], re.M)
        if m:
            out["initial"][key] = float(m.group(1))
    for i in range(1, len(parts), 2):
        body = parts[i + 1]
        d = {"epoch": int(parts[i])}
        m = re.search(r"loss pos:\s*%s.*?loss velocity:\s*%s\s+%ss" % (NUM, NUM, NUM), body)
        if m:
            d["loss_pos"], d["seconds"] = float(m.group(1)), float(m.group(3))
        for key in ("MAE", "RMSE", "Matching", "Stability", "Ligand collision", "Binding collision"):
            m = re.search(r"^%s train:\s*%s\s+test:\s*%s" % (key, NUM, NUM), body, re.M)
            if m:
                d[key] = float(m.group(2))
        out["epochs"].append(d)
    for m in re.finditer(r"^best (MAE|RMSE|Matching|Stability|Ligand collision|Binding collision) train:\s*%s\s+test:\s*%s"
                         % (NUM, NUM), txt, re.M):
        out["best"][m.group(1)] = float(m.group(3))
    m = re.search(r"^FPS:\s*%s" % NUM, txt, re.M)
    if m:
        out["fps"] = float(m.group(1))
    if not out["best"] and out["epochs"]:      # corrida interrumpida: minimo/maximo observado
        for key in ("MAE", "RMSE", "Matching"):
            v = [e[key] for e in out["epochs"] if key in e]
            if v:
                out["best"][key] = min(v)
        v = [e["Stability"] for e in out["epochs"] if "Stability" in e]
        if v:
            out["best"]["Stability"] = max(v)
    return out


def parse_grad_log(path):
    txt = open(path, errors="replace").read()
    res, cur = {"configs": {}, "per_frame_evals": None}, None
    for line in txt.splitlines():
        m = re.search(r"\[(\w+) \| ventana (\d+)\]\s+evaluaciones del modelo:\s*(\d+)", line)
        if m:
            cur = "%s_w%s" % (m.group(1), m.group(2))
            res["configs"][cur] = {"evals": int(m.group(3))}
            continue
        m = re.match(r"\s+(\w+_model)\s+parametros con gradiente:\s*\d+/\s*\d+\s+norma:\s*%s" % NUM, line)
        if m and cur:
            res["configs"][cur][m.group(1)] = float(m.group(2))
        m = re.search(r"por fotograma:\s*\[([\d,\s]+)\]", line)
        if m:
            res["per_frame_evals"] = [int(x) for x in m.group(1).split(",")]
    return res


def parse_bench_log(path):
    txt = open(path, errors="replace").read()
    res = {}
    m = re.search(r"protein_model por evaluate: sin cache (\d+), con cache (\d+)", txt)
    if m:
        res["calls_without"], res["calls_with"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"sin cache %s s, con cache %s s -> %sx" % (NUM, NUM, NUM), txt)
    if m:
        res["seconds_without"], res["seconds_with"], res["speedup"] = (float(m.group(i)) for i in (1, 2, 3))
    m = re.search(r"trayectoria predicha:\s*%s" % NUM, txt)
    if m:
        res["max_diff"] = float(m.group(1))
    return res


def read_csv_table(path):
    with open(path, newline="") as f:
        return list(csv.reader(f))


# ------------------------------------------------------------------ datos
class Data:
    def __init__(self, root, results):
        self.root, self.results = root, results
        self.json = json.load(open(os.path.join(root, "data", "measurements.json")))
        self.logs = {}
        for _, log, _, _, _ in LONG + SHORT:
            p = os.path.join(results, "logs", log + ".log")
            if os.path.exists(p):
                parsed = parse_train_log(p)
                if parsed["epochs"] or parsed["best"]:
                    self.logs[log] = parsed
        p = os.path.join(results, "logs", "grad.log")
        self.grad = parse_grad_log(p) if os.path.exists(p) else None
        if self.grad is not None and not self.grad["configs"]:
            self.grad = None
        p = os.path.join(results, "logs", "bench.log")
        self.bench = parse_bench_log(p) if os.path.exists(p) else None
        if self.bench is not None and "speedup" not in self.bench:
            self.bench = None
        self.base_metrics, self.base_frames = {}, None
        p = os.path.join(results, "baselines_metrics.csv")
        if os.path.exists(p):
            for r in read_csv_table(p)[1:]:
                self.base_metrics[r[0]] = {"MAE": float(r[1]), "RMSE": float(r[2]),
                                           "Matching": float(r[3]), "Stability": float(r[4])}
        p = os.path.join(results, "baselines_per_frame.csv")
        if os.path.exists(p):
            rows = read_csv_table(p)
            self.base_frames = {"frames": [int(r[0]) for r in rows[1:]]}
            for j, name in enumerate(rows[0][1:], start=1):
                self.base_frames[name] = [float(r[j]) for r in rows[1:]]
        self.npz = {}
        for _, _, out, _, _ in LONG + SHORT:
            p = os.path.join(results, "runs", out, "trajectory.npz")
            if os.path.exists(p):
                try:
                    d = np.load(p)
                    self.npz[out] = {k: d[k] for k in ("ligand_trajectory_target_list",
                                                       "ligand_trajectory_pred_list", "ligand_atom_list")}
                except Exception as e:                       # noqa: BLE001
                    print("AVISO: no se pudo leer", p, e)

    # --- valores con su fuente
    def frozen(self, key="RMSE"):
        q = self.base_metrics.get("quieto")
        if q:
            return q[key], "log"
        for _, log, _, _, _ in SHORT:
            if log in self.logs and key in self.logs[log]["initial"]:
                return self.logs[log]["initial"][key], "log"
        return self.json["frozen_ligand"][key], "json"

    def best(self, run_key, key):
        for rk, log, _, _, _ in LONG + SHORT:
            if rk != run_key:
                continue
            if log in self.logs and key in self.logs[log]["best"]:
                return self.logs[log]["best"][key], "log"
            sect = "long_25_epochs" if run_key.endswith("25") else "two_epochs"
            meth = run_key.split("_")[0]
            j = self.json[sect].get(meth, {})
            name = ("best_" + key) if sect == "long_25_epochs" else key
            if name in j:
                return j[name], "json"
        return None, None

    def ref_rmse(self):
        out = {}
        names = {"vel_amortiguada": "vel_amort", "vel_const_5_pasos": "vel_const_5", "vel_const_1_paso": "vel_const"}
        for jk, bk in names.items():
            if bk in self.base_metrics:
                out[jk] = (self.base_metrics[bk]["RMSE"], "log")
            else:
                out[jk] = (self.json["references_rmse"][jk], "json")
        return out

    def grad_cfg(self):
        if self.grad:
            return {k: v for k, v in self.grad["configs"].items()}, "log"
        return self.json["gradient_norms"], "json"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="both", color="#e3e3e3", lw=0.7)
    ax.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  ->", os.path.relpath(path, ROOT))


# ------------------------------------------------------------------ graficas
def fig_rmse_summary(D, path):
    rows = []                                   # (etiqueta, valor, color, estilo)
    for rk, _, _, lab, meth in LONG:
        v, _ = D.best(rk, "RMSE")
        if v is not None:
            rows.append((lab, v, C[meth], "solid"))
    for rk, _, _, lab, meth in SHORT:
        v, _ = D.best(rk, "RMSE")
        if v is not None:
            rows.append((lab, v, C[meth], "light"))
    rows.append(("Ligando quieto", D.frozen()[0], C["frozen"], "hatch"))
    refs = D.ref_rmse()
    for jk, lab in (("vel_amortiguada", "Vel. amortiguada"), ("vel_const_5_pasos", "Vel. const. (5 pasos)"),
                    ("vel_const_1_paso", "Vel. const. (1 paso)")):
        rows.append((lab, refs[jk][0], C["ref"], "ref"))
    xmax = 5.0
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1.2))
    for i, (lab, v, col, st) in enumerate(rows):
        w = min(v, xmax)
        kw = dict(color=col, edgecolor="#222222", height=0.62, linewidth=1.0)
        if st == "light":
            kw.update(color=col, alpha=0.38)
        if st == "hatch":
            kw.update(color="white", hatch="////", edgecolor="#222222", linewidth=1.6)
        ax.barh(i, w, **kw)
        txt = "%.3f" % v + (" (fuera de escala)" if v > xmax else "")
        ax.text(max(w, D.frozen()[0]) + 0.07, i, txt, va="center", fontsize=9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, xmax + 1.2)
    ax.set_xlabel("RMSE de la simulacion libre, fotogramas 80-99 (Å)")
    ax.axvline(D.frozen()[0], color=C["frozen"], ls=":", lw=1.2)
    ax.set_title("RMSE por metodo (menor es mejor)", loc="left", fontsize=11, fontweight="bold")
    style(ax)
    ax.grid(axis="y", visible=False)
    save(fig, path)


def fig_training_curves(D, path):
    runs = [(lab, log, m) for _, log, _, lab, m in LONG if log in D.logs and len(D.logs[log]["epochs"]) >= 3]
    if not runs:
        return False
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, key, ttl in zip(axs, ("RMSE", "Matching", "Stability"),
                            ("RMSE (Å) ↓", "Matching ↓", "Stability (%) ↑")):
        for lab, log, m in runs:
            ep = [e for e in D.logs[log]["epochs"] if key in e]
            ax.plot([e["epoch"] for e in ep], [e[key] for e in ep], color=C[m], lw=1.8, marker="o", ms=3, label=lab)
        ax.axhline(D.frozen(key)[0], color=C["frozen"], ls="--", lw=1.3, label="ligando quieto")
        ax.set_xlabel("epoca")
        ax.set_title(ttl, loc="left", fontsize=10, fontweight="bold")
        style(ax)
    axs[0].legend(frameon=False, fontsize=8)
    save(fig, path)
    return True


def per_frame(npz):
    t, p = npz["ligand_trajectory_target_list"].astype(float), npz["ligand_trajectory_pred_list"].astype(float)
    err = np.linalg.norm(p - t, axis=-1).mean(-1)
    disp = np.linalg.norm(t - t[0], axis=-1).mean(-1)
    return err, disp


def fig_per_frame(D, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    drawn = False
    have_long = any(o in D.npz for _, _, o, _, _ in LONG)
    for _, _, out, lab, m in (LONG if have_long else SHORT):
        if out in D.npz:
            err, _ = per_frame(D.npz[out])
            ax.plot(80 + np.arange(len(err)), err, color=C[m], lw=1.8, label=lab)
            drawn = True
    if D.base_frames:
        fr = D.base_frames["frames"]
        for name, lab, st in (("quieto", "ligando quieto", "--"), ("vel_amort", "vel. amortiguada", ":")):
            if name in D.base_frames:
                ax.plot(fr, D.base_frames[name], color=C["frozen"] if name == "quieto" else C["ref"], ls=st, lw=1.6, label=lab)
                drawn = True
    else:
        k = D.json["per_frame_error_known"]
        ax.plot(k["frames"], k["quieto"], color=C["frozen"], ls="--", marker="o", ms=4, lw=1.6, label="ligando quieto (json)")
        ax.plot(k["frames"], k["vel_amortiguada"], color=C["ref"], ls=":", marker="s", ms=4, lw=1.6, label="vel. amortiguada (json)")
        if not any(o in D.npz for _, _, o, _, _ in LONG + SHORT):
            ax.plot(k["frames"], k["entrenado_euler_2ep"], color=C["euler"], marker="^", ms=5, lw=1.8,
                    label="Euler 2 ep (json)")
        drawn = True
    if not drawn:
        plt.close(fig)
        return False
    ax.set_xticks([80, 85, 90, 95, 99])
    ax.set_xlabel("fotograma de la simulacion libre")
    ax.set_ylabel("error medio por atomo (Å)")
    ax.set_title("Error por fotograma", loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    save(fig, path)
    return True


def first_npz(D):
    for _, _, out, lab, _ in LONG + SHORT:
        if out in D.npz:
            return out, lab, D.npz[out]
    return None


def fig_rmsd_reference(D, path):
    f = first_npz(D)
    if not f:
        return False
    out, lab, n = f
    err, disp = per_frame(n)
    x = 80 + np.arange(len(err))
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(x, err, color=C["real"], lw=2, label="error de prediccion (%s)" % lab)
    ax.plot(x, disp, color="#c77700", lw=2, label="desplazamiento de la referencia desde el fotograma 80")
    ax.set_xlabel("fotograma")
    ax.set_ylabel("RMSD (Å)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax)
    save(fig, path)
    return True


RAD = {1: .31, 5: .84, 6: .69, 7: .71, 8: .66, 9: .57, 15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20, 53: 1.39}
CPK = {1: "#cfcfcf", 6: "#555555", 7: "#3050f8", 8: "#e8362b", 9: "#6ccf3a", 15: "#ff8000", 16: "#e6c200", 17: "#1ff01f"}


def fig_ligand_frames(D, path, frames=(88, 99)):
    f = first_npz(D)
    if not f:
        return False
    out, lab, n = f
    real, pred = n["ligand_trajectory_target_list"].astype(float), n["ligand_trajectory_pred_list"].astype(float)
    Z = n["ligand_atom_list"].astype(int) + 1
    fig, axs = plt.subplots(1, len(frames), figsize=(4.6 * len(frames), 4.4))
    for ax, fr in zip(np.atleast_1d(axs), frames):
        k = fr - 80
        if not 0 <= k < len(real):
            continue
        r, p = real[k], pred[k]
        c = r.mean(0)
        _, _, vt = np.linalg.svd(r - c, full_matrices=False)
        R, P = (r - c) @ vt[:2].T, (p - c) @ vt[:2].T
        rad = np.array([RAD.get(int(z), 0.8) for z in Z])
        d = np.linalg.norm(r[:, None] - r[None], axis=-1)
        ii, jj = np.where((d < 1.2 * (rad[:, None] + rad[None])) & (d > 0.4) & (np.triu(np.ones_like(d), 1) > 0))
        for i, j in zip(ii, jj):
            ax.plot(R[[i, j], 0], R[[i, j], 1], color=C["real"], lw=1.6, zorder=2)
            ax.plot(P[[i, j], 0], P[[i, j], 1], color=C["pred"], lw=1.6, zorder=2)
        for a in range(len(Z)):
            ax.plot([R[a, 0], P[a, 0]], [R[a, 1], P[a, 1]], color="#bbbbbb", lw=0.6, zorder=1)
        ax.scatter(R[:, 0], R[:, 1], s=34, c=C["real"], zorder=3, label="MD de referencia")
        ax.scatter(P[:, 0], P[:, 1], s=34, c=C["pred"], zorder=3, label="prediccion")
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title("fotograma %d | error %.2f Å" % (fr, np.linalg.norm(r - p, axis=1).mean()), fontsize=10)
    h, l = np.atleast_1d(axs)[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Ligando en el bolsillo (%s), proyeccion PCA de la referencia" % lab, fontsize=10, y=1.0)
    save(fig, path)
    return True


def fig_grad_norms(D, path):
    cfg, _ = D.grad_cfg()
    names = [("euler_w1", "Euler, ventana 1\n(por defecto)"), ("euler_w2", "Euler, ventana 2"), ("rk4_w1", "RK4, ventana 1")]
    names = [(k, l) for k, l in names if k in cfg]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    vel = [cfg[k]["velocity_model"] for k, _ in names]
    frc = [cfg[k]["complex_model"] for k, _ in names]
    ax.bar(x - 0.19, vel, 0.36, color=C["euler"], label="red de velocidad (MLP)")
    ax.bar(x + 0.19, frc, 0.36, color=C["taylor2"], label="red de fuerza (complejo)")
    for xi, v, f in zip(x, vel, frc):
        ax.text(xi - 0.19, v * 1.3, "%.1e" % v, ha="center", fontsize=8)
        ax.text(xi + 0.19, f * 1.3, "%.1e" % f, ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(1e-14, 1e1)
    ax.set_xticks(x)
    ax.set_xticklabels(["%s\nfuerza / velocidad = %.0e" % (l, cfg[k]["complex_model"] / cfg[k]["velocity_model"])
                        for k, l in names])
    ax.set_ylabel("norma del gradiente")
    ax.set_title("Quien recibe gradiente con cada integrador", loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax)
    save(fig, path)
    return True


def fig_engineering(D, path):
    tg = D.json["time_grid"]
    rollout_actual = tg["rollout_steps_actual"]
    if D.grad and D.grad["per_frame_evals"]:
        rollout_actual = sum(D.grad["per_frame_evals"])
    b = D.bench if D.bench else None
    if b:
        sec = (b["seconds_without"], b["seconds_with"])
    else:
        sec = (D.json["protein_cache"]["rollout_seconds_without"], D.json["protein_cache"]["rollout_seconds_with"])
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.9))
    ax = axs[0]
    lab = ["entrenamiento\n(78 ventanas)", "simulacion\n(20 fotogramas)"]
    act, ex = [tg["train_steps_actual"], rollout_actual], [tg["train_steps_exact"], tg["rollout_steps_exact"]]
    x = np.arange(2)
    ax.bar(x - 0.19, act, 0.36, color="#b5b5b5", label="malla de torchdiffeq (float32)")
    ax.bar(x + 0.19, ex, 0.36, color=C["taylor1"], label="malla exacta")
    for xi, a, e in zip(x, act, ex):
        ax.text(xi - 0.19, a + 1.5, str(a), ha="center", fontsize=9)
        ax.text(xi + 0.19, e + 1.5, str(e), ha="center", fontsize=9)
        ax.text(xi, max(a, e) + 12, "+%.0f%%" % (100 * (a - e) / e), ha="center", fontsize=9, color="#444444")
    ax.set_xticks(x); ax.set_xticklabels(lab)
    ax.set_ylim(0, max(act) * 1.3)
    ax.set_ylabel("evaluaciones del modelo")
    ax.set_title("Pasos espurios por redondeo", loc="left", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    style(ax)
    ax = axs[1]
    ax.bar([0, 1], sec, 0.55, color=["#b5b5b5", C["euler"]])
    for xi, s in zip([0, 1], sec):
        ax.text(xi, s + 0.15, "%.2f s" % s, ha="center", fontsize=9)
    ax.text(0.5, max(sec) * 1.12, "%.2f×" % (sec[0] / sec[1]), ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["sin cache", "con cache de la\nproteina"])
    ax.set_ylim(0, max(sec) * 1.3)
    ax.set_ylabel("tiempo de la simulacion (s)")
    ax.set_title("Cache de la rama de proteina", loc="left", fontsize=10, fontweight="bold")
    style(ax)
    fig.tight_layout()
    save(fig, path)
    return True


# ------------------------------------------------------------------ tabla
def fmt(v, nd=3):
    return "—" if v is None else ("%.*f" % (nd, v))


def write_summary(D, figs, path):
    L = ["# Resumen de mediciones",
         "",
         "Generado por `make_figures.py`. Columna *fuente*: `log` = leido de `results/`, `json` = tomado de `data/measurements.json`.",
         "",
         "Complejo 3SNC (MISATO_100), entrenamiento en los fotogramas 0-79, simulacion libre 79→99, semilla 42, CPU.",
         "",
         "## Metricas de la simulacion libre (mejor valor de cada metrica)", "",
         "| metodo | RMSE (Å) | Matching | Stability (%) | MAE (Å) | fuente |", "|---|---:|---:|---:|---:|---|"]
    fz = {k: D.frozen(k) for k in ("RMSE", "Matching", "Stability", "MAE")}
    L.append("| ligando quieto (sin entrenar) | %s | %s | %s | %s | %s |" % (
        fmt(fz["RMSE"][0]), fmt(fz["Matching"][0]), fmt(fz["Stability"][0], 2), fmt(fz["MAE"][0]), fz["RMSE"][1]))
    for rk, _, _, lab, _ in LONG + SHORT:
        vals = {k: D.best(rk, k) for k in ("RMSE", "Matching", "Stability", "MAE")}
        if vals["RMSE"][0] is None:
            continue
        src = ",".join(sorted({v[1] for v in vals.values() if v[1]}))
        L.append("| %s | %s | %s | %s | %s | %s |" % (lab, fmt(vals["RMSE"][0]), fmt(vals["Matching"][0]),
                                                      fmt(vals["Stability"][0], 2), fmt(vals["MAE"][0]), src))
    L += ["", "Matching: menor es mejor. Stability: mayor es mejor. Cada metrica se reporta en su mejor epoca, "
              "por lo que RMSE, Matching y Stability pueden venir de epocas distintas.", ""]
    imp = []
    f0 = fz["RMSE"][0]
    for rk, _, _, lab, _ in LONG:
        v, _ = D.best(rk, "RMSE")
        if v is not None:
            imp.append("%s: %.1f%%" % (lab, 100 * (f0 - v) / f0))
    if imp:
        L += ["Mejora del RMSE respecto al ligando quieto: " + "; ".join(imp) + ".", ""]
    refs = D.ref_rmse()
    L += ["## Referencias sin entrenar (RMSE, Å)", "", "| referencia | RMSE | fuente |", "|---|---:|---|"]
    for jk, lab in (("vel_amortiguada", "velocidad amortiguada (0.9/fotograma)"),
                    ("vel_const_5_pasos", "velocidad constante, media de 5 pasos"),
                    ("vel_const_1_paso", "velocidad constante, 1 paso")):
        L.append("| %s | %s | %s |" % (lab, fmt(refs[jk][0]), refs[jk][1]))
    cfg, src = D.grad_cfg()
    L += ["", "## Gradiente por submodulo (una ventana de entrenamiento, modelo sin entrenar)", "",
          "| configuracion | evaluaciones | red de velocidad | red de fuerza (complejo) | fuerza / velocidad | fuente |",
          "|---|---:|---:|---:|---:|---|"]
    for k, lab in (("euler_w1", "Euler, ventana 1 (por defecto)"), ("euler_w2", "Euler, ventana 2"), ("rk4_w1", "RK4, ventana 1")):
        if k in cfg:
            v, f = cfg[k]["velocity_model"], cfg[k]["complex_model"]
            L.append("| %s | %s | %.2e | %.2e | %.1e | %s |" % (lab, cfg[k].get("evals", "—"), v, f, f / v, src))
    tg = D.json["time_grid"]
    pc = D.json["protein_cache"]
    if D.bench:
        pc = dict(pc, rollout_seconds_without=D.bench["seconds_without"], rollout_seconds_with=D.bench["seconds_with"],
                  speedup=D.bench["speedup"], protein_model_calls_without=D.bench.get("calls_without", pc["protein_model_calls_without"]),
                  protein_model_calls_with=D.bench.get("calls_with", pc["protein_model_calls_with"]),
                  max_trajectory_difference_A=D.bench.get("max_diff", pc["max_trajectory_difference_A"]))
    L += ["", "## Ingenieria", "",
          "| medicion | valor | fuente |", "|---|---|---|",
          "| pasos de integracion en entrenamiento (78 ventanas) | %d con la malla de torchdiffeq vs %d exactos | json |" % (tg["train_steps_actual"], tg["train_steps_exact"]),
          "| evaluaciones en la simulacion (20 fotogramas) | %d vs %d exactas | %s |" % (
              sum(D.grad["per_frame_evals"]) if D.grad and D.grad["per_frame_evals"] else tg["rollout_steps_actual"],
              tg["rollout_steps_exact"], "log" if D.grad and D.grad["per_frame_evals"] else "json"),
          "| tiempo de la simulacion | %.2f s sin cache → %.2f s con cache (%.2f×) | %s |" % (
              pc["rollout_seconds_without"], pc["rollout_seconds_with"], pc["speedup"], "log" if D.bench else "json"),
          "| llamadas a la rama de proteina | %s → %s | %s |" % (pc["protein_model_calls_without"], pc["protein_model_calls_with"], "log" if D.bench else "json"),
          "| diferencia maxima de trayectoria con cache | %.1e Å | %s |" % (pc["max_trajectory_difference_A"], "log" if D.bench else "json"),
          "| tiempo por epoca (CPU) | ≈%d s | json |" % D.json["setup"]["epoch_seconds_cpu"]]
    last = []
    for rk, log, _, lab, _ in LONG:
        if log in D.logs and D.logs[log]["epochs"]:
            e = D.logs[log]["epochs"][-1]
            last.append("| %s | %d | %s | %s | %s |" % (lab, e["epoch"], fmt(e.get("RMSE")), fmt(e.get("Matching")), fmt(e.get("Stability"), 2)))
    if last:
        L += ["", "## Ultima epoca de las corridas largas", "", "| corrida | epoca | RMSE | Matching | Stability |",
              "|---|---:|---:|---:|---:|"] + last
    L += ["", "## Graficas", ""]
    caps = {"fig_rmse_summary.png": "RMSE por metodo", "fig_training_curves.png": "Curvas de entrenamiento (25 epocas)",
            "fig_per_frame_error.png": "Error por fotograma", "fig_rmsd_reference.png": "Error de prediccion vs desplazamiento de la referencia",
            "fig_ligand_frames.png": "Ligando en el bolsillo", "fig_grad_norms.png": "Gradiente por submodulo",
            "fig_engineering.png": "Pasos espurios y cache de proteina"}
    for f in figs:
        L += ["### " + caps.get(f, f), "", "![%s](../figures/%s)" % (caps.get(f, f), f), ""]
    open(path, "w").write("\n".join(L) + "\n")
    print("  ->", os.path.relpath(path, ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--figures", default=os.path.join(ROOT, "figures"))
    a = ap.parse_args()
    os.makedirs(a.figures, exist_ok=True)
    D = Data(ROOT, a.results)
    print("Logs leidos:", ", ".join(sorted(D.logs)) or "ninguno (se usa data/measurements.json)")
    print("Trayectorias leidas:", ", ".join(sorted(D.npz)) or "ninguna")
    made = []
    for name, fn in (("fig_rmse_summary.png", fig_rmse_summary), ("fig_training_curves.png", fig_training_curves),
                     ("fig_per_frame_error.png", fig_per_frame), ("fig_rmsd_reference.png", fig_rmsd_reference),
                     ("fig_ligand_frames.png", fig_ligand_frames), ("fig_grad_norms.png", fig_grad_norms),
                     ("fig_engineering.png", fig_engineering)):
        ok = fn(D, os.path.join(a.figures, name))
        if ok is None or ok:
            made.append(name)
        else:
            print("  (omitida %s: faltan datos en results/)" % name)
            old = os.path.join(a.figures, name)
            if os.path.exists(old):
                os.remove(old)
    write_summary(D, made, os.path.join(a.results, "summary.md"))


if __name__ == "__main__":
    main()
