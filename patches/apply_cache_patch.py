"""Aplica una cache de protein_model a models/NeuralMD_Binding01_2nd_ODE.py.

Uso (desde NeuralMD/examples, con el entorno Geom3D activo):
    python apply_cache_patch.py

Que hace:
  * La proteina es fija y su representacion no depende de la posicion del
    ligando ni del tiempo. En el original se recalcula en cada paso.
  * Con el parche, esa representacion se guarda y se reutiliza SOLO cuando el
    modelo esta en eval() y sin gradientes (la simulacion / evaluate).
  * En entrenamiento el comportamiento es exactamente el original.
  * La cache se invalida sola si cambian los pesos, los buffers o los tensores
    de entrada de la proteina.
  * Se puede apagar con la variable de entorno NEURALMD_PROTEIN_CACHE=0.

Deja una copia del archivo original en models/NeuralMD_Binding01_2nd_ODE.py.bak
"""
import os
import shutil
import sys

PATH = os.path.join("models", "NeuralMD_Binding01_2nd_ODE.py")

if not os.path.exists(PATH):
    sys.exit("No encuentro {}. Ejecuta este script desde NeuralMD/examples.".format(PATH))

src = open(PATH).read()

if "_residue_repr" in src:
    print("El parche ya estaba aplicado; no se cambia nada.")
    sys.exit(0)

# 1) import os
old = "import torch\nimport torch.nn as nn\n"
assert src.count(old) == 1, "No encuentro los imports esperados."
src = src.replace(old, "import os\n\n" + old, 1)

# 2) estado de la cache y metodo auxiliar, justo antes de forward
old = "        return\n\n    def forward(self, t, input_data, condition):\n"
assert src.count(old) == 1, "No encuentro el final de __init__ / inicio de forward."
new = '''        # Cache de la representacion de la proteina (solo en eval y sin gradientes).
        # Se desactiva con la variable de entorno NEURALMD_PROTEIN_CACHE=0.
        self.protein_cache_enabled = os.environ.get("NEURALMD_PROTEIN_CACHE", "1") == "1"
        self._protein_cache = None

        return

    def _residue_repr(self, condition, protein_index):
        inputs = tuple(condition[i + protein_index] for i in range(5))

        def compute():
            return self.protein_model(
                pos_N=inputs[0],
                pos_Ca=inputs[1],
                pos_C=inputs[2],
                residue_type=inputs[3].long(),
                batch=inputs[4].long(),
            )

        use_cache = self.protein_cache_enabled and (not self.training) and (not torch.is_grad_enabled())
        if not use_cache:
            return compute()

        key = (
            tuple(t._version for t in inputs),
            tuple((id(p), p._version) for p in self.protein_model.parameters()),
            tuple((id(b), b._version) for b in self.protein_model.buffers()),
        )
        cache = self._protein_cache
        if (cache is not None and cache["key"] == key
                and all(a is b for a, b in zip(cache["inputs"], inputs))):
            return cache["value"]

        value = compute()
        self._protein_cache = {"key": key, "inputs": inputs, "value": value}
        return value

    def forward(self, t, input_data, condition):
'''
src = src.replace(old, new, 1)

# 3) usar la cache dentro de forward
old = '''        residue_repr = self.protein_model(
            pos_N=condition[0 + protein_index],
            pos_Ca=condition[1 + protein_index],
            pos_C=condition[2 + protein_index],
            residue_type=condition[3 + protein_index].long(),
            batch=condition[4 + protein_index].long(),
        )
'''
assert src.count(old) == 1, "No encuentro la llamada a protein_model en forward."
src = src.replace(old, "        residue_repr = self._residue_repr(condition, protein_index)\n", 1)

compile(src, PATH, "exec")  # falla aqui si algo quedo mal, antes de escribir

shutil.copy(PATH, PATH + ".bak")
with open(PATH, "w") as f:
    f.write(src)
print("Parche aplicado a {} (copia del original en {}.bak).".format(PATH, PATH))
