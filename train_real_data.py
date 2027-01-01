"""
Chargeur et script d'entraînement sur jeux de données réels :
1. TL-GMS Robot Joint Friction Dataset (Mendeley Data : data/TL-GMS_dataset.zip ou CSVs)
2. NASA Robonaut Teleoperation Dataset (MIT DSpace : sensordata.mat)

Usage :
  python3 train_real_data.py --dataset tlgms --path data/TL-GMS_dataset.zip
  python3 train_real_data.py --dataset robonaut --path data/sensordata.mat
"""

import argparse
import copy
import csv
import io
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from multijoints import LatentSDESystem, load_config, train_one_epoch, validate


def _smooth_reference(theta: torch.Tensor, dt: float, kernel_size: int = 9) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construit une trajectoire de référence lissée (theta_d, omega_d) à partir de theta."""
    pad_len = kernel_size // 2
    padded = torch.nn.functional.pad(theta.T.unsqueeze(0), (pad_len, pad_len), mode="replicate")
    theta_d = torch.nn.functional.avg_pool1d(padded, kernel_size=kernel_size, stride=1).squeeze(0).T
    omega_d = torch.zeros_like(theta_d)
    if theta_d.shape[0] >= 3:
        omega_d[1:-1] = (theta_d[2:] - theta_d[:-2]) / (2.0 * dt)
        omega_d[0] = (theta_d[1] - theta_d[0]) / dt
        omega_d[-1] = (theta_d[-1] - theta_d[-2]) / dt
    elif theta_d.shape[0] == 2:
        omega_d[:] = (theta_d[1] - theta_d[0]) / dt
    return theta_d, omega_d


def _find_column(headers: Sequence[str], candidates: Sequence[str]) -> Optional[int]:
    lowered = [h.strip().lower() for h in headers]
    for cand in candidates:
        for idx, name in enumerate(lowered):
            if cand in name:
                return idx
    return None


def _parse_tlgms_csv(
    reader_lines: io.TextIOBase,
    dt: float = 1.0 / 30.0,
    seq_len: int = 300,
) -> List[Dict[str, torch.Tensor]]:
    """Parse un CSV TL-GMS (30 Hz) et le découpe en séquences de longueur seq_len."""
    rows = list(csv.reader(reader_lines))
    if len(rows) < 2:
        return []
    headers = rows[0]

    # Détecte les colonnes d'angle articulaire (ex: angle, q, pos, j2_pos...)
    angle_cols = [
        i for i, h in enumerate(headers)
        if any(k in h.strip().lower() for k in ("angle", "pos", "q_", "theta"))
        and "vel" not in h.strip().lower()
    ]
    if not angle_cols:
        # Fallback : première colonne numérique après un éventuel timestamp
        angle_cols = [1] if len(headers) > 1 else [0]

    data = []
    for row in rows[1:]:
        if not row:
            continue
        try:
            data.append([float(row[c]) for c in angle_cols])
        except ValueError:
            continue

    if len(data) < seq_len:
        return []

    arr = torch.tensor(data, dtype=torch.float32)  # (T_total, N_cols)
    samples: List[Dict[str, torch.Tensor]] = []
    for start in range(0, arr.shape[0] - seq_len + 1, seq_len):
        th = arr[start : start + seq_len]
        th_d, om_d = _smooth_reference(th, dt=dt)
        samples.append({"theta": th, "theta_d": th_d, "omega_d": om_d})
    return samples


def load_tlgms_dataset(
    path: str,
    dt: float = 1.0 / 30.0,
    seq_len: int = 300,
) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
    """
    Charge les fichiers CSV depuis data/TL-GMS_dataset.zip ou un dossier de CSVs.
    Sépare les fichiers *_train* / *_dev* / *_val* si présents, sinon split 80/20.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Fichier TL-GMS introuvable : {p}. "
            "Téléchargez TL-GMS_dataset.zip depuis https://data.mendeley.com/datasets/9skyypysy2/1"
        )

    train_samples: List[Dict[str, torch.Tensor]] = []
    val_samples: List[Dict[str, torch.Tensor]] = []

    if p.is_file() and p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv") and not n.startswith("__MACOSX")]
            for name in sorted(csv_names):
                with zf.open(name) as raw:
                    text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
                    parsed = _parse_tlgms_csv(text, dt=dt, seq_len=seq_len)
                lower = name.lower()
                if "val" in lower or "test" in lower or "trial" in lower or "dev" in lower:
                    val_samples.extend(parsed)
                else:
                    train_samples.extend(parsed)
    elif p.is_dir():
        for csv_path in sorted(p.rglob("*.csv")):
            with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
                parsed = _parse_tlgms_csv(f, dt=dt, seq_len=seq_len)
            lower = csv_path.name.lower()
            if "val" in lower or "test" in lower or "trial" in lower or "dev" in lower:
                val_samples.extend(parsed)
            else:
                train_samples.extend(parsed)
    else:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            train_samples.extend(_parse_tlgms_csv(f, dt=dt, seq_len=seq_len))

    if not val_samples and len(train_samples) >= 5:
        split = int(0.8 * len(train_samples))
        val_samples = train_samples[split:]
        train_samples = train_samples[:split]

    return train_samples, val_samples


def load_robonaut_dataset(
    mat_path: str,
    dt: float = 0.02,
    n_joints: int = 6,
) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
    """Charge sensordata.mat (NASA Robonaut) : 35 essais train (locs 0..6), 10 val (locs 7..8)."""
    import scipy.io

    mat = scipy.io.loadmat(mat_path)
    q_all = mat["armdata"][:, 48 : 48 + n_joints, :, :].astype(np.float32)

    def build(loc_indices):
        ds = []
        for loc in loc_indices:
            for tr in range(q_all.shape[2]):
                th = torch.tensor(q_all[:, :, tr, loc])
                th_d, om_d = _smooth_reference(th, dt=dt)
                ds.append({"theta": th, "theta_d": th_d, "omega_d": om_d})
        return ds

    return build(range(0, 7)), build(range(7, 9))


def make_stable_config(base_cfg: dict, dt: float, n_joints: int) -> dict:
    """Adapte dt et les gains PD (K, D) pour garantir la stabilité d'Euler symplectique."""
    cfg = copy.deepcopy(base_cfg)
    cfg["physical"]["dt"] = dt
    cfg["physical"]["n_joints"] = n_joints

    J = cfg["physical"]["J"]
    if isinstance(J, list):
        J = (J + [J[-1]] * n_joints)[:n_joints]
    else:
        J = [float(J)] * n_joints

    cfg["physical"]["J"] = J
    # Choix conservateur : h*D/J <= 0.25 et h^2*K/J <= 0.02
    max_D_ratio = 0.2 / dt
    max_K_ratio = 0.015 / (dt * dt)
    cfg["physical"]["D"] = [min(10.0, max_D_ratio) * j for j in J]
    cfg["physical"]["K"] = [min(30.0, max_K_ratio) * j for j in J]
    cfg["physical"]["tau_max"] = (cfg["physical"]["tau_max"] + [1.0] * n_joints)[:n_joints]
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Entraînement LatentSDESystem sur données réelles")
    parser.add_argument("--dataset", choices=("tlgms", "robonaut"), default="tlgms")
    parser.add_argument("--path", default="data/TL-GMS_dataset.zip")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-3)
    args = parser.parse_args()

    base_cfg = load_config("config.json")
    if args.dataset == "tlgms":
        dt = 1.0 / 30.0
        train_ds, val_ds = load_tlgms_dataset(args.path, dt=dt)
    else:
        dt = 0.02
        train_ds, val_ds = load_robonaut_dataset(args.path, dt=dt)

    if not train_ds:
        raise RuntimeError(f"Aucune séquence trouvée dans {args.path}")

    n_joints = train_ds[0]["theta"].shape[-1]
    cfg = make_stable_config(base_cfg, dt=dt, n_joints=n_joints)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=max(1, len(val_ds)), shuffle=False)

    model = LatentSDESystem(cfg)
    print(f"Dataset={args.dataset} | train={len(train_ds)} | val={len(val_ds)} | n_joints={n_joints} | dt={dt:.4f}s")
    print("Baseline val:", validate(model, val_loader, "cpu"))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    for ep in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, "cpu")
        val_m = validate(model, val_loader, "cpu")
        print(
            f"Epoch {ep:2d} | train={tr_loss:.6f} | "
            f"val_total={val_m['track_gap_total']:.6f} "
            f"(stop={val_m['track_gap_stop']:.6f}, move={val_m['track_gap_move']:.6f})"
        )


if __name__ == "__main__":
    main()
