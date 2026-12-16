#!/usr/bin/env bash
# Sustituye tu ruta personal ($HOME) por "~" en los logs, antes de subirlos a GitHub.
# LC_ALL=C evita "illegal byte sequence" de sed en macOS con caracteres no UTF-8.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export LC_ALL=C
if sed --version >/dev/null 2>&1; then SEDI=(sed -i); else SEDI=(sed -i ''); fi
for f in "$ROOT"/results/logs/*; do
  [ -f "$f" ] || continue
  "${SEDI[@]}" "s#$HOME#~#g" "$f"
done
echo "Rutas personales sustituidas en results/logs/."
if grep -rIl "$HOME" "$ROOT" --exclude-dir=.git 2>/dev/null | head -n 5 | grep -q .; then
  echo "AVISO: aun quedan archivos con tu ruta:"; grep -rIl "$HOME" "$ROOT" --exclude-dir=.git | head
fi
