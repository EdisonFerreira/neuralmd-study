#!/usr/bin/env python3
"""English figures for the portfolio, drawn from data/measurements.json only.
Usage: python scripts/make_figures_en.py [data/measurements.json] [out_dir]
Needs numpy-free matplotlib only."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "data/measurements.json"
out = sys.argv[2] if len(sys.argv) > 2 else "figures/en"
os.makedirs(out, exist_ok=True)
D = json.load(open(src, encoding="utf-8"))

PAPER, INK, MUTED, GRID = "#faf6f0", "#140b0b", "#5a4a47", "#e6ddd2"
RED, DEEP, BLUSH, GRAY = "#c1121f", "#8c0d16", "#f2b8b0", "#9a918c"
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 11,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True,
})
def save(fig, name):
    fig.savefig(os.path.join(out, name), dpi=200, bbox_inches="tight"); plt.close(fig)

# 1. gradient norms --------------------------------------------------------
g = D["gradient_norms"]
cfg = [("euler_w1", "Euler, 1-frame window\n(default)"), ("euler_w2", "Euler, 2-frame window"), ("rk4_w1", "RK4, 1-frame window")]
vel = [g[k]["velocity_model"] for k, _ in cfg]
frc = [g[k]["complex_model"] for k, _ in cfg]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
w = .36
for i, (v, f) in enumerate(zip(vel, frc)):
    ax.bar(i - w/2 - .01, v, w, color=INK, label="velocity network" if i == 0 else None)
    ax.bar(i + w/2 + .01, f, w, color=RED, label="force network" if i == 0 else None)
    ax.text(i - w/2 - .01, v*1.5, f"{v:.1e}", ha="center", fontsize=9)
    ax.text(i + w/2 + .01, f*1.5, f"{f:.1e}", ha="center", fontsize=9)
ax.set_yscale("log"); ax.set_ylim(1e-14, 1e1)
ax.set_xticks(range(3)); ax.set_xticklabels([f"{l}\nforce / velocity = {f/v:.0e}".replace("e-0", "e-") for (_, l), f, v in zip(cfg, frc, vel)], fontsize=9)
ax.set_ylabel("gradient norm"); ax.set_title("Who receives gradient, by integrator", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper left")
save(fig, "nmd_gradient_en.png")

# 2. RMSE vs baselines -----------------------------------------------------
L, T, R = D["long_25_epochs"], D["two_epochs"], D["references_rmse"]
rows = [
 ("Euler, 25 epochs", L["euler"]["best_RMSE"], RED, 1),
 ("Taylor-1, 25 epochs", L["taylor1"]["best_RMSE"], RED, 1),
 ("Taylor-2, 25 epochs", L["taylor2"]["best_RMSE"], RED, 1),
 ("Euler, 2 epochs", T["euler"]["RMSE"], RED, .45),
 ("Taylor-1, 2 epochs", T["taylor1"]["RMSE"], RED, .45),
 ("Taylor-2, 2 epochs", T["taylor2"]["RMSE"], RED, .45),
 ("Frozen ligand (baseline)", D["frozen_ligand"]["RMSE"], INK, 1),
 ("Damped velocity", R["vel_amortiguada"], GRAY, 1),
 ("Constant velocity, 5 steps", R["vel_const_5_pasos"], GRAY, 1),
 ("Constant velocity, 1 step", R["vel_const_1_paso"], GRAY, 1),
]
XMAX = 5.5
fig, ax = plt.subplots(figsize=(7.2, 4.9))
for i, (name, v, c, a) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.barh(y, min(v, XMAX-.2), .66, color=c, alpha=a, hatch="//" if "Frozen" in name else None, edgecolor=INK if "Frozen" in name else "none", linewidth=1)
    ax.text(max(min(v, XMAX-.2), D["frozen_ligand"]["RMSE"]) + .1, y, f"{v:.3f}" + ("  (off scale)" if v > XMAX else ""), va="center", fontsize=9)
ax.axvline(D["frozen_ligand"]["RMSE"], color=INK, ls=":", lw=1.2)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=9)
ax.set_xlim(0, XMAX + 1); ax.set_xlabel("free-rollout RMSE, frames 80–99 (Å, lower is better)")
ax.grid(axis="y", visible=False)
ax.set_title("Trained variants vs. trivial predictors", loc="left", fontweight="bold")
save(fig, "nmd_rmse_en.png")

# 3. engineering -----------------------------------------------------------
tg, pc = D["time_grid"], D["protein_cache"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
xs = [0, 1]; w = .36
act = [tg["train_steps_actual"], tg["rollout_steps_actual"]]; ex = [tg["train_steps_exact"], tg["rollout_steps_exact"]]
for i in range(2):
    a1.bar(xs[i]-w/2-.01, act[i], w, color=GRAY, label="default float32 grid" if i == 0 else None)
    a1.bar(xs[i]+w/2+.01, ex[i], w, color=RED, label="exact grid" if i == 0 else None)
    a1.text(xs[i]-w/2-.01, act[i]+2, str(act[i]), ha="center", fontsize=9)
    a1.text(xs[i]+w/2+.01, ex[i]+2, str(ex[i]), ha="center", fontsize=9)
    a1.text(xs[i], max(act[i], ex[i]) + 14, f"+{(act[i]/ex[i]-1)*100:.0f}%", ha="center", fontweight="bold", color=DEEP)
a1.set_xticks(xs); a1.set_xticklabels(["training\n(78 windows)", "rollout\n(20 frames)"])
a1.set_ylabel("model evaluations"); a1.set_ylim(0, 130); a1.legend(frameon=False, loc="upper right", fontsize=9)
a1.set_title("Spurious steps from rounding", loc="left", fontweight="bold")
a2.bar(0, pc["rollout_seconds_without"], .55, color=GRAY); a2.bar(1, pc["rollout_seconds_with"], .55, color=RED)
a2.text(0, pc["rollout_seconds_without"]+.2, f'{pc["rollout_seconds_without"]} s', ha="center", fontsize=9)
a2.text(1, pc["rollout_seconds_with"]+.2, f'{pc["rollout_seconds_with"]} s', ha="center", fontsize=9)
a2.text(.5, 10.2, f'{pc["speedup"]}×', ha="center", fontweight="bold", fontsize=14, color=DEEP)
a2.set_xticks([0, 1]); a2.set_xticklabels(["no cache", "receptor cache"]); a2.set_ylim(0, 11.5)
a2.set_ylabel("rollout time (s)"); a2.set_title("Receptor-branch cache", loc="left", fontweight="bold")
fig.tight_layout(); save(fig, "nmd_engineering_en.png")
print("written to", out)
