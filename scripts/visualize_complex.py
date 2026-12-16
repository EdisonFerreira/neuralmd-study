"""Visualiza el complejo enzima-ligando a partir de out/trajectory.npz.

Uso (desde NeuralMD/examples; necesita: pip install plotly):
    python visualize_complex.py --npz out/trajectory.npz --out viz_3SNC
Genera en la carpeta indicada:
    complejo.html       figura 3D interactiva (rotar/zoom, deslizador y boton Play sobre los 20 fotogramas)
    ligando_real.pdb    ligando de la MD (20 modelos)   -> abrir con PyMOL / ChimeraX / VMD
    ligando_pred.pdb    ligando predicho por el modelo (20 modelos)
    proteina_CA.pdb     C-alfa de la proteina
Colores: ligando real = azul, predicho = rojo; proteina = gris (C-alfa dentro de --radius A del ligando destacados).
Nota: la proteina esta fija (modelo semi-flexible); el npz solo trae el esqueleto N, CA, C.
"""
import argparse, os
import numpy as np
import plotly.graph_objects as go

# Radios covalentes (A) y nombres de elemento; el npz guarda Z-1 en ligand_atom_list.
RAD = {1: .31, 5: .84, 6: .69, 7: .71, 8: .66, 9: .57, 15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20, 53: 1.39}
SYM = {1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}
CPK = {"H": "#d9d9d9", "C": "#555555", "N": "#3050f8", "O": "#e8362b", "F": "#6ccf3a",
       "P": "#ff8000", "S": "#e6c200", "Cl": "#1ff01f", "Br": "#a62929", "I": "#940094", "B": "#ffb5b5"}


def bonds_from(pos, Z, scale=1.2):
    r = np.array([RAD.get(int(z), 0.8) for z in Z])
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    lim = scale * (r[:, None] + r[None])
    i, j = np.where((d < lim) & (d > 0.4) & (np.triu(np.ones_like(d), 1) > 0))
    return list(zip(i, j))


def line_xyz(pos, bonds):
    x, y, z = [], [], []
    for i, j in bonds:
        x += [pos[i, 0], pos[j, 0], None]; y += [pos[i, 1], pos[j, 1], None]; z += [pos[i, 2], pos[j, 2], None]
    return x, y, z


def write_pdb(path, frames, Z, name):
    with open(path, "w") as f:
        for k, pos in enumerate(frames, 1):
            f.write("MODEL     %4d\n" % k)
            for n, (z, p) in enumerate(zip(Z, pos), 1):
                s = SYM.get(int(z), "X")
                f.write("HETATM%5d %-4s LIG L   1    %8.3f%8.3f%8.3f  1.00  0.00          %2s\n" % (n, s, p[0], p[1], p[2], s))
            f.write("ENDMDL\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="out/trajectory.npz")
    ap.add_argument("--out", default="viz_3SNC")
    ap.add_argument("--radius", type=float, default=10.0, help="radio (A) para resaltar C-alfa cercanos")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    d = np.load(a.npz)
    real = d["ligand_trajectory_target_list"].astype(float)       # [20, atomos, 3]
    pred = d["ligand_trajectory_pred_list"].astype(float)
    Z = d["ligand_atom_list"].astype(int) + 1
    prot = d["protein_target_list"].astype(float)
    ca = prot[d["mask_ca"].astype(bool)]
    nF = real.shape[0]
    first_frame = 80  # la simulacion libre cubre los fotogramas 80..99
    elems = [SYM.get(int(z), "X") for z in Z]
    bonds = bonds_from(real[0], Z)

    cen = real.reshape(-1, 3).mean(0)
    near = np.linalg.norm(ca - cen, axis=1) < (a.radius + np.linalg.norm(real.reshape(-1, 3) - cen, axis=1).max())
    pocket = ca[near]

    def atoms_trace(pos, name, edge):
        return go.Scatter3d(x=pos[:, 0], y=pos[:, 1], z=pos[:, 2], mode="markers", name=name,
                            marker=dict(size=6, color=[CPK.get(e, "#999") for e in elems], line=dict(width=3, color=edge)),
                            text=[f"{e}{i}" for i, e in enumerate(elems)], hoverinfo="text")

    def bonds_trace(pos, name, col):
        x, y, z = line_xyz(pos, bonds)
        return go.Scatter3d(x=x, y=y, z=z, mode="lines", line=dict(width=5, color=col), name=name, showlegend=False, hoverinfo="skip")

    fig = go.Figure([
        go.Scatter3d(x=ca[:, 0], y=ca[:, 1], z=ca[:, 2], mode="lines", line=dict(width=2, color="#c8c8c8"), name="cadena C-alfa", hoverinfo="skip"),
        go.Scatter3d(x=pocket[:, 0], y=pocket[:, 1], z=pocket[:, 2], mode="markers", name=f"C-alfa a <{a.radius:.0f} A",
                     marker=dict(size=3, color="#8a8a8a")),
        bonds_trace(real[0], "real", "#1f5fbf"), atoms_trace(real[0], "ligando real (MD)", "#1f5fbf"),
        bonds_trace(pred[0], "pred", "#d62728"), atoms_trace(pred[0], "ligando predicho", "#d62728"),
    ])
    frames = []
    for k in range(nF):
        err = np.linalg.norm(real[k] - pred[k], axis=1).mean()
        frames.append(go.Frame(name=str(k), traces=[2, 3, 4, 5], layout=dict(title=f"fotograma {first_frame + k}  |  error medio por atomo = {err:.2f} A"),
                               data=[bonds_trace(real[k], "", "#1f5fbf"), atoms_trace(real[k], "", "#1f5fbf"),
                                     bonds_trace(pred[k], "", "#d62728"), atoms_trace(pred[k], "", "#d62728")]))
    fig.frames = frames
    # Encuadre alrededor del ligando
    allp = np.concatenate([real.reshape(-1, 3), pred.reshape(-1, 3)])
    lo, hi = allp.min(0) - 9, allp.max(0) + 9
    scene = dict(xaxis=dict(range=[lo[0], hi[0]], visible=False), yaxis=dict(range=[lo[1], hi[1]], visible=False),
                 zaxis=dict(range=[lo[2], hi[2]], visible=False), aspectmode="data")
    fig.update_layout(
        title=f"fotograma {first_frame}", scene=scene, margin=dict(l=0, r=0, t=50, b=0), height=720,
        updatemenus=[dict(type="buttons", x=0.02, y=0.02, buttons=[
            dict(label="Play", method="animate", args=[None, dict(frame=dict(duration=350, redraw=True), fromcurrent=True)]),
            dict(label="Pausa", method="animate", args=[[None], dict(frame=dict(duration=0), mode="immediate")])])],
        sliders=[dict(active=0, x=0.15, len=0.8, currentvalue=dict(prefix="fotograma ", visible=False),
                      steps=[dict(label=str(first_frame + k), method="animate", args=[[str(k)], dict(frame=dict(duration=0, redraw=True), mode="immediate")]) for k in range(nF)])])
    fig.write_html(os.path.join(a.out, "complejo.html"), include_plotlyjs=True, auto_play=False)

    write_pdb(os.path.join(a.out, "ligando_real.pdb"), real, Z, "real")
    write_pdb(os.path.join(a.out, "ligando_pred.pdb"), pred, Z, "pred")
    with open(os.path.join(a.out, "proteina_CA.pdb"), "w") as f:
        for n, p in enumerate(ca, 1):
            f.write("ATOM  %5d  CA  GLY A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C\n" % (n, n, p[0], p[1], p[2]))
    print("Listo:", os.path.abspath(a.out))
    print(f"ligando: {len(Z)} atomos, {len(bonds)} enlaces inferidos | C-alfa: {len(ca)} | cerca del ligando: {len(pocket)}")


if __name__ == "__main__":
    main()
