"""Anade a main_MISATO_single_traj_NeuralMD.py un propagador en serie (tipo Neumann).

Uso (desde NeuralMD/examples, entorno Geom3D activo):
    python apply_taylor2_patch.py

Nuevos valores de --ODE_method:
    taylor1  : orden 1 (= Euler) pero con malla temporal EXACTA (sin pasos extra por redondeo float32)
    taylor2  : orden 2:  x1 = x0 + h*v0 + (h^2/2)*a0 ;  v1 = v0 + h*a0
               -> la fuerza (a0) entra en la posicion, asi que las redes de fuerza reciben gradiente.
               Misma cantidad de evaluaciones del modelo que Euler.
Los metodos originales (euler, rk4) no cambian. Copia del original: *.bak
"""
import os, shutil, sys

PATH = "main_MISATO_single_traj_NeuralMD.py"
if not os.path.exists(PATH):
    sys.exit("Ejecuta esto desde NeuralMD/examples.")
src = open(PATH).read()
if "def integrate(" in src:
    print("Ya estaba aplicado."); sys.exit(0)

helper = '''
def integrate(model, y0, t, condition, method, step_size):
    """odeint, mas propagadores en serie 'taylor1' / 'taylor2' con malla exacta."""
    if method not in ("taylor1", "taylor2"):
        return odeint(model, y0, t, condition=condition, method=method, options={"step_size": step_size})
    v, x = y0
    n_steps = max(1, int(round(float((t[1] - t[0]).item()) / step_size)))
    h = float((t[1] - t[0]).item()) / n_steps
    for _ in range(n_steps):
        a0, dx = model(t[0], (v, x), condition)   # a0 = fuerza/masa, dx = velocidad
        if method == "taylor2":
            x = x + h * dx + 0.5 * h * h * a0
        else:
            x = x + h * dx
        v = v + h * a0
    return torch.stack([y0[0], v]), torch.stack([y0[1], x])

'''
marker = "\ndef train(loader):"
assert src.count(marker) == 1
src = src.replace(marker, helper + marker, 1)

old = "odeint(binding_model, (velocity_init, ligand_pos_init), traj_idx_tensor, condition=condition, method=args.ODE_method, options={\"step_size\": step_size})"
new = "integrate(binding_model, (velocity_init, ligand_pos_init), traj_idx_tensor, condition, args.ODE_method, step_size)"
assert src.count(old) == 2, src.count(old)
src = src.replace(old, new)

old = 'choices=["euler", "rk4", "euler_adjoint", "rk4_adjoint"]'
assert src.count(old) == 1
src = src.replace(old, 'choices=["euler", "rk4", "euler_adjoint", "rk4_adjoint", "taylor1", "taylor2"]')

compile(src, PATH, "exec")
shutil.copy(PATH, PATH + ".bak2")
open(PATH, "w").write(src)
print("Listo. Copia previa en", PATH + ".bak2")
