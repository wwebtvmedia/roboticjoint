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
import random
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from multijoints import LatentSDESystem, load_config, save_checkpoint, train_one_epoch, validate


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
    seq_len: int = 200,
    max_samples: Optional[int] = None,
) -> List[Dict[str, torch.Tensor]]:
    """Parse un CSV TL-GMS (30 Hz) en respectant valid==1 et reset==1."""
    rows = csv.reader(reader_lines)
    headers = next(rows, None)
    if not headers:
        return []

    lowered = [h.strip().lower() for h in headers]
    q_cols = [i for i, h in enumerate(lowered) if h in ("q1", "q2", "q3", "q4", "q5", "q6")]
    if not q_cols:
        q_cols = [
            i for i, h in enumerate(lowered)
            if any(k in h for k in ("angle", "pos", "q_", "theta")) and "vel" not in h
        ]
    if not q_cols:
        q_cols = [1] if len(headers) > 1 else [0]

    valid_col = lowered.index("valid") if "valid" in lowered else None
    reset_col = lowered.index("reset") if "reset" in lowered else None

    samples: List[Dict[str, torch.Tensor]] = []
    segment: List[List[float]] = []

    def flush_segment():
        nonlocal segment
        if len(segment) >= seq_len:
            arr = torch.tensor(segment, dtype=torch.float32)
            for start in range(0, arr.shape[0] - seq_len + 1, seq_len):
                th = arr[start : start + seq_len]
                th_d, om_d = _smooth_reference(th, dt=dt)
                samples.append({"theta": th, "theta_d": th_d, "omega_d": om_d})
                if max_samples is not None and len(samples) >= max_samples:
                    break
        segment = []

    for row in rows:
        if not row:
            continue
        if reset_col is not None and row[reset_col].strip() == "1" and segment:
            flush_segment()
            if max_samples is not None and len(samples) >= max_samples:
                break
        if valid_col is not None and row[valid_col].strip() != "1":
            continue
        try:
            segment.append([float(row[c]) for c in q_cols])
        except ValueError:
            continue

    if max_samples is None or len(samples) < max_samples:
        flush_segment()
    return samples


def load_tlgms_dataset(
    path: str,
    dt: float = 1.0 / 30.0,
    seq_len: int = 200,
    max_train_samples: Optional[int] = 160,
    max_val_samples: Optional[int] = 80,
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

    def handle_stream(name: str, text: io.TextIOBase):
        lower = name.lower()
        if "bias" in lower:
            return
        is_val = any(k in lower for k in ("val", "test", "trial", "dev"))
        if is_val:
            rem = None if max_val_samples is None else max(0, max_val_samples - len(val_samples))
            if rem != 0:
                val_samples.extend(_parse_tlgms_csv(text, dt=dt, seq_len=seq_len, max_samples=rem))
        else:
            rem = None if max_train_samples is None else max(0, max_train_samples - len(train_samples))
            if rem != 0:
                train_samples.extend(_parse_tlgms_csv(text, dt=dt, seq_len=seq_len, max_samples=rem))

    if p.is_file() and p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv") and not n.startswith("__MACOSX")]
            for name in sorted(csv_names):
                with zf.open(name) as raw:
                    handle_stream(name, io.TextIOWrapper(raw, encoding="utf-8", errors="replace"))
    elif p.is_dir():
        for csv_path in sorted(p.rglob("*.csv")):
            with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
                handle_stream(csv_path.name, f)
    else:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            handle_stream(p.name, f)

    if not val_samples and len(train_samples) >= 5:
        split = int(0.8 * len(train_samples))
        val_samples = train_samples[split:]
        train_samples = train_samples[:split]

    return train_samples, val_samples


def _make_init_window(
    seq: torch.Tensor,
    start: int,
    window: int,
) -> torch.Tensor:
    """Extrait les `window` pas réels précédant `start` (ou réplique à gauche au début du run)."""
    if start >= window:
        return seq[start - window : start]
    hist = seq[:start] if start > 0 else seq[:1]
    pad = window - hist.shape[0]
    if pad > 0:
        hist = torch.cat([hist[:1].expand(pad, *hist.shape[1:]), hist], dim=0)
    return hist


def _parse_tlgms_torque_csv(
    reader_lines: io.TextIOBase,
    seq_len: int = 150,
    window: int = 64,
    max_samples: Optional[int] = None,
    min_peak_vel: float = 0.05,
    joint_col_name: str = "q2",
    seed: int = 42,
) -> List[Dict[str, torch.Tensor]]:
    """Parse un CSV TL-GMS avec échantillonnage uniforme (réservoir) sur tous les runs."""
    rows = csv.reader(reader_lines)
    headers = next(rows, None)
    if not headers:
        return []

    lowered = [h.strip().lower() for h in headers]
    if joint_col_name not in lowered or "velocity" not in lowered or "target" not in lowered:
        raise ValueError(f"Colonnes requises manquantes dans {headers}")

    q_idx = lowered.index(joint_col_name)
    v_idx = lowered.index("velocity")
    t_idx = lowered.index("target")
    temp_idx = lowered.index("temperature") if "temperature" in lowered else None
    load_idx = lowered.index("load") if "load" in lowered else None
    valid_idx = lowered.index("valid") if "valid" in lowered else None
    reset_idx = lowered.index("reset") if "reset" in lowered else None

    rng = random.Random(seed)
    samples: List[Dict[str, torch.Tensor]] = []
    seen = 0
    seg_q: List[float] = []
    seg_v: List[float] = []
    seg_tau: List[float] = []
    seg_ctx: List[List[float]] = []

    def add_sample(sample: Dict[str, torch.Tensor]):
        nonlocal seen
        seen += 1
        if max_samples is None or len(samples) < max_samples:
            samples.append(sample)
        else:
            j = rng.randrange(seen)
            if j < max_samples:
                samples[j] = sample

    def flush():
        nonlocal seg_q, seg_v, seg_tau, seg_ctx
        if len(seg_q) >= seq_len:
            q_t = torch.tensor(seg_q, dtype=torch.float32).unsqueeze(-1)
            v_t = torch.tensor(seg_v, dtype=torch.float32).unsqueeze(-1)
            tau_t = torch.tensor(seg_tau, dtype=torch.float32).unsqueeze(-1)
            ctx_t = torch.tensor(seg_ctx, dtype=torch.float32).unsqueeze(-2)  # (T, 1, 2)
            for start in range(0, q_t.shape[0] - seq_len + 1, seq_len):
                v_win = v_t[start : start + seq_len]
                if v_win.abs().max().item() < min_peak_vel:
                    continue
                add_sample({
                    "theta": q_t[start : start + seq_len],
                    "omega": v_win,
                    "tau_target": tau_t[start : start + seq_len],
                    "context": ctx_t[start : start + seq_len],
                    "init_theta": _make_init_window(q_t, start, window),
                    "init_omega": _make_init_window(v_t, start, window),
                })
        seg_q, seg_v, seg_tau, seg_ctx = [], [], [], []

    for row in rows:
        if not row:
            continue
        if reset_idx is not None and row[reset_idx].strip() == "1" and seg_q:
            flush()
        if valid_idx is not None and row[valid_idx].strip() != "1":
            continue
        try:
            q_val = float(row[q_idx])
            v_val = float(row[v_idx])
            tau_val = float(row[t_idx])
            temp_val = float(row[temp_idx]) if temp_idx is not None else 0.0
            load_val = float(row[load_idx]) if load_idx is not None else 0.0
            seg_q.append(q_val)
            seg_v.append(v_val)
            seg_tau.append(tau_val)
            seg_ctx.append([temp_val, load_val])
        except ValueError:
            continue

    flush()
    return samples


def load_tlgms_torque_dataset(
    path: str,
    seq_len: int = 150,
    window: int = 64,
    max_train_samples: Optional[int] = 600,
    max_val_samples: Optional[int] = 200,
    min_peak_vel: float = 0.05,
    joint: str = "q2",
) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
    """Charge J2 ou J3 (*_train.csv et *_validation/development.csv) pour tau_f (N·m)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Fichier TL-GMS introuvable : {p}")

    prefix = "J3" if joint.lower() in ("q3", "j3") else "J2"
    joint_col = "q3" if prefix == "J3" else "q2"
    train_name = f"{prefix}_train.csv"
    val_name = f"{prefix}_validation.csv"

    train_samples: List[Dict[str, torch.Tensor]] = []
    val_samples: List[Dict[str, torch.Tensor]] = []

    with zipfile.ZipFile(p, "r") as zf:
        if train_name in zf.namelist():
            with zf.open(train_name) as raw:
                train_samples = _parse_tlgms_torque_csv(
                    io.TextIOWrapper(raw, encoding="utf-8", errors="replace"),
                    seq_len=seq_len,
                    window=window,
                    max_samples=max_train_samples,
                    min_peak_vel=min_peak_vel,
                    joint_col_name=joint_col,
                )
        if val_name not in zf.namelist():
            val_name = f"{prefix}_development.csv"
        if val_name in zf.namelist():
            with zf.open(val_name) as raw:
                val_samples = _parse_tlgms_torque_csv(
                    io.TextIOWrapper(raw, encoding="utf-8", errors="replace"),
                    seq_len=seq_len,
                    window=window,
                    max_samples=max_val_samples,
                    min_peak_vel=min_peak_vel,
                    joint_col_name=joint_col,
                )
    if train_samples:
        ctx_cat = torch.cat([s["context"] for s in train_samples], dim=0)
        mean = ctx_cat.mean(dim=0, keepdim=True)
        std = ctx_cat.std(dim=0, keepdim=True).clamp_min(1e-6)
        for s in train_samples:
            s["context"] = (s["context"] - mean) / std
        for s in val_samples:
            s["context"] = (s["context"] - mean) / std
    return train_samples, val_samples


def rollout_friction_torque(
    model: LatentSDESystem,
    theta: torch.Tensor,
    omega: torch.Tensor,
    context: Optional[torch.Tensor] = None,
    init_theta: Optional[torch.Tensor] = None,
    init_omega: Optional[torch.Tensor] = None,
    noise: bool = True,
) -> torch.Tensor:
    """Prédit tau_f(t) sur une trajectoire (B, T, 1) avec warm-start sur la fenêtre passée."""
    if init_theta is not None and init_omega is not None:
        z = model.encode_window(init_theta, init_omega)
    else:
        z = model.encode_window(theta[:, :1], omega[:, :1])
    preds = []
    T = theta.shape[1]
    for t in range(T):
        ctx_t = context[:, t] if context is not None else None
        preds.append(model.predict_friction(z, omega[:, t], joint_count=1, context=ctx_t))
        if t < T - 1:
            ctx_next = context[:, t + 1] if context is not None else None
            z = model.latent_step(z, omega[:, t + 1], noise=noise, context=ctx_next)
    return torch.stack(preds, dim=1)


@torch.no_grad()
def evaluate_torque(model: LatentSDESystem, loader: DataLoader) -> Dict[str, float]:
    model.eval()
    sq_err = 0.0
    abs_err = 0.0
    n_pts = 0
    all_targets = []
    all_preds = []
    for batch in loader:
        pred = rollout_friction_torque(
            model,
            batch["theta"],
            batch["omega"],
            context=batch.get("context"),
            init_theta=batch.get("init_theta"),
            init_omega=batch.get("init_omega"),
            noise=False,
        )
        tgt = batch["tau_target"]
        diff = pred - tgt
        sq_err += float((diff ** 2).sum().item())
        abs_err += float(diff.abs().sum().item())
        n_pts += int(tgt.numel())
        all_targets.append(tgt.reshape(-1))
        all_preds.append(pred.reshape(-1))
    if n_pts == 0:
        return {"rmse_nm": 0.0, "mae_nm": 0.0, "r2": 0.0}
    y = torch.cat(all_targets)
    var = float(((y - y.mean()) ** 2).sum().item())
    r2 = 1.0 - (sq_err / max(var, 1e-12))
    return {
        "rmse_nm": float(np.sqrt(sq_err / n_pts)),
        "mae_nm": abs_err / n_pts,
        "r2": r2,
    }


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
    parser.add_argument("--dataset", choices=("tlgms", "tlgms-torque", "robonaut"), default="tlgms")
    parser.add_argument("--path", default="data/TL-GMS_dataset.zip")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--tau-max", type=float, default=12.0)
    parser.add_argument("--joint", choices=("q2", "q3"), default="q2")
    args = parser.parse_args()

    base_cfg = load_config("config.json")
    if args.dataset == "tlgms-torque":
        dt = 1.0 / 30.0
        train_ds, val_ds = load_tlgms_torque_dataset(args.path, joint=args.joint)
        cfg = make_stable_config(base_cfg, dt=dt, n_joints=1)
        cfg["physical"]["tau_max"] = [args.tau_max]
        cfg["model"]["decoder"]["context_dim"] = 2
        model = LatentSDESystem(cfg)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=max(1, len(val_ds)), shuffle=False)
        print(f"Dataset=tlgms-torque ({args.joint}+temp+load) | train={len(train_ds)} | val={len(val_ds)} | tau_max={args.tau_max} Nm")
        print("Baseline val:", evaluate_torque(model, val_loader))

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
        sigma0_init = float(cfg["model"]["sde"]["sigma0_init"])
        best_rmse = float("inf")
        best_metrics: Dict[str, float] = {}
        stale_epochs = 0

        for ep in range(1, args.epochs + 1):
            progress = ep / args.epochs
            model.sigma0.fill_(sigma0_init * (1.0 - progress) ** 2)
            model.train()
            total_mse, nb = 0.0, 0
            for batch in train_loader:
                optimizer.zero_grad()
                pred = rollout_friction_torque(
                    model,
                    batch["theta"],
                    batch["omega"],
                    context=batch.get("context"),
                    init_theta=batch.get("init_theta"),
                    init_omega=batch.get("init_omega"),
                    noise=True,
                )
                loss = torch.nn.functional.mse_loss(pred, batch["tau_target"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_mse += float(loss.item())
                nb += 1
            scheduler.step()
            metrics = evaluate_torque(model, val_loader)
            if metrics["rmse_nm"] < best_rmse:
                best_rmse = metrics["rmse_nm"]
                best_metrics = metrics
                stale_epochs = 0
                Path("checkpoints").mkdir(exist_ok=True)
                ckpt_name = f"checkpoints/best_tlgms_{args.joint}_torque.pt" if args.joint != "q2" else "checkpoints/best_tlgms_torque.pt"
                save_checkpoint(model, optimizer, scheduler, ep, cfg, ckpt_name)
            else:
                stale_epochs += 1

            print(
                f"Epoch {ep:2d} | lr={scheduler.get_last_lr()[0]:.5f} | train_mse={total_mse / max(nb, 1):.4f} | "
                f"val_rmse={metrics['rmse_nm']:.4f} Nm | val_mae={metrics['mae_nm']:.4f} Nm | R2={metrics['r2']:.4f}"
            )
            if stale_epochs >= args.patience:
                print(f"Early stopping à l'époque {ep} (meilleur val_rmse={best_rmse:.4f} Nm, R2={best_metrics['r2']:.4f})")
                break
        return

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
