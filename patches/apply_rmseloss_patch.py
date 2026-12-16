"""Anade la clase RMSELoss a main_MISATO_single_traj_NeuralMD.py.

Uso (desde NeuralMD/examples, entorno Geom3D activo):
    python apply_rmseloss_patch.py

Por que: el script original usa nn.RMSELoss, que no existe en PyTorch 2.2
(AttributeError). Este parche define la clase y reemplaza las referencias.
Es idempotente. Copia del original: main_MISATO_single_traj_NeuralMD.py.bak0
"""
import os, re, shutil, sys

PATH = "main_MISATO_single_traj_NeuralMD.py"
if not os.path.exists(PATH):
    sys.exit("Ejecuta esto desde NeuralMD/examples.")
src = open(PATH).read()
if re.search(r"^class RMSELoss", src, re.M):
    print("RMSELoss ya estaba definida; no se cambia nada."); sys.exit(0)

CLASS = '''class RMSELoss(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.mse = nn.MSELoss(reduction=reduction)

    def forward(self, pred, target):
        return torch.sqrt(self.mse(pred, target))


'''
n_refs = src.count("nn.RMSELoss")
if n_refs == 0:
    print("No hay referencias a nn.RMSELoss; el script ya funciona con tu PyTorch. No se cambia nada."); sys.exit(0)
src = src.replace("nn.RMSELoss", "RMSELoss")

m = re.search(r"^(def |class )", src, re.M)      # antes de la primera funcion o clase de nivel superior
assert m, "No encuentro donde insertar la clase."
src = src[:m.start()] + CLASS + src[m.start():]
assert re.search(r"^import torch\.nn as nn|^from torch import nn", src, re.M) or "nn." in src, "Falta 'nn' en los imports."
compile(src, PATH, "exec")
shutil.copy(PATH, PATH + ".bak0")
open(PATH, "w").write(src)
print("Listo: RMSELoss definida y {} referencia(s) reemplazada(s). Copia previa: {}.bak0".format(n_refs, PATH))
