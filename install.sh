#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

echo "=== 1. Création de l'environnement virtuel (${VENV_DIR}) ==="
"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

echo "=== 2. Mise à jour de pip ==="
pip install --upgrade pip

echo "=== 3. Installation des dépendances (PyTorch, MuJoCo, Matplotlib, NumPy) ==="
pip install -r requirements.txt

echo "=== 4. Vérification de l'installation ==="
python -c "import torch, mujoco, matplotlib, numpy; print('PyTorch:', torch.__version__, '| MuJoCo:', mujoco.__version__)"

echo "=== Installation terminée avec succès ==="
echo "Activez l'environnement avec : source ${VENV_DIR}/bin/activate"
echo "Puis lancez la démo avec     : python demo_mujoco.py"
