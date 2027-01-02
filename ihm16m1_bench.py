"""
Banc de test et validation PC pour STM32 Nucleo + X-NUCLEO-IHM16M1 (STSPIN830) + moteur Gimbal 3 fils.

Modes :
  1. --simulate : simule la télémétrie d'un petit moteur gimbal 12V sur IHM16M1
                  (courbe de Stribeck + bruit courant/vitesse) sans carte branchée.
  2. --port /dev/ttyACM0 : lit la télémétrie série envoyée par la Nucleo (ST-Link VCP),
                  sauvegarde le CSV, identifie l'axe (identify_axis.py) et valide LatentSDESystem.
"""

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from identify_axis import compact_sde_config, identify_axis_parameters
from multijoints import LatentSDESystem, load_config
from train_real_data import rollout_friction_torque


def simulate_gimbal_telemetry(
    duration_s: float = 8.0,
    dt: float = 0.01,
    vbus: float = 12.0,
    k_t: float = 0.14,
    j_eff: float = 0.004,
    seed: int = 42,
) -> List[Dict[str, float]]:
    """Simule un balayage multi-vitesse sur petit moteur gimbal (12V, <= 1.5A RMS)."""
    rng = np.random.default_rng(seed)
    n_steps = int(duration_s / dt)
    rows: List[Dict[str, float]] = []

    theta = 0.0
    omega = 0.0
    temp = 28.0
    for i in range(n_steps):
        t = i * dt
        # Balayage basse -> moyenne -> haute vitesse pour couvrir Boundary / Mixed / Hydrodynamic
        omega_ref = 1.8 * np.sin(2.0 * np.pi * 0.25 * t) + 0.6 * np.sin(2.0 * np.pi * 0.9 * t)
        tau_cmd = 0.12 * (omega_ref - omega) + j_eff * 2.5 * np.cos(2.0 * np.pi * 0.25 * t)
        # Courbe de Stribeck réelle du gimbal
        tau_c = 0.035
        tau_s = 0.055
        v_s = 0.12
        b_visc = 0.006
        tau_f = (tau_c + (tau_s - tau_c) * np.exp(-((omega / v_s) ** 2))) * np.tanh(omega / 0.02) + b_visc * omega

        acc = (tau_cmd - tau_f) / j_eff
        omega = omega + acc * dt
        theta = theta + omega * dt
        current = float(np.clip(tau_cmd / k_t + rng.normal(0.0, 0.015), -1.5, 1.5))
        temp += 0.002

        rows.append({
            "time_s": t,
            "theta_rad": theta,
            "omega_rad_s": omega + float(rng.normal(0.0, 0.005)),
            "current_a": current,
            "vbus_v": vbus,
            "temp_c": temp,
            "tau_cmd_nm": current * k_t,
            "tau_f_true_nm": tau_f,
        })
    return rows


def read_nucleo_serial(port: str, baud: int, duration_s: float) -> List[Dict[str, float]]:
    """Lit les trames CSV émises par la Nucleo sur ST-Link (/dev/ttyACM0)."""
    import serial  # pyserial

    rows: List[Dict[str, float]] = []
    t_end = time.perf_counter() + duration_s
    with serial.Serial(port, baudrate=baud, timeout=0.2) as ser:
        ser.reset_input_buffer()
        # Démarre l'acquisition si le firmware attend 'START'
        ser.write(b"START\n")
        while time.perf_counter() < t_end:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line or line.startswith("#") or line.lower().startswith("time"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            try:
                t_val = float(parts[0])
                th_val = float(parts[1])
                om_val = float(parts[2])
                cur_val = float(parts[3])
                vbus_val = float(parts[4]) if len(parts) > 4 else 12.0
                temp_val = float(parts[5]) if len(parts) > 5 else 25.0
                rows.append({
                    "time_s": t_val,
                    "theta_rad": th_val,
                    "omega_rad_s": om_val,
                    "current_a": cur_val,
                    "vbus_v": vbus_val,
                    "temp_c": temp_val,
                    "tau_cmd_nm": cur_val * 0.14,
                })
            except ValueError:
                continue
        ser.write(b"STOP\n")
    return rows


def save_bench_csv(rows: List[Dict[str, float]], out_csv: str) -> None:
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_bench_pipeline(
    rows: List[Dict[str, float]],
    dt: float = 0.01,
    epochs: int = 25,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Identifie l'axe, entraîne le modèle compact LatentSDE et évalue la précision."""
    th = np.array([r["theta_rad"] for r in rows], dtype=np.float64)
    om = np.array([r["omega_rad_s"] for r in rows], dtype=np.float64)
    cur = np.array([r["current_a"] for r in rows], dtype=np.float64)
    tau = np.array([r["tau_cmd_nm"] for r in rows], dtype=np.float64)
    temp = np.array([r["temp_c"] for r in rows], dtype=np.float64)

    # 1. Identification d'axe physique (lissage léger de omega pour dériver qdd proprement)
    om_smooth = np.convolve(np.pad(om, (2, 2), mode="edge"), np.ones(5) / 5.0, mode="valid")
    id_res = identify_axis_parameters(th, om_smooth, tau, dt=dt, current=cur, temperature=temp, fit_steps=350)

    # 2. Calcul du couple de frottement résiduel : tau_f = tau_cmd - J_eff * qdd
    qdd = np.gradient(om_smooth, dt)
    tau_f_est = tau - id_res.j_eff * qdd

    # 3. Entraînement & validation du modèle compact LatentSDESystem (split 70/30)
    seq_len = min(60, max(20, len(rows) // 8))
    win = 32
    samples = []
    ctx_raw = np.column_stack([temp, np.zeros_like(temp)]).astype(np.float32)
    ctx_mean = ctx_raw.mean(axis=0, keepdims=True)
    ctx_std = np.maximum(ctx_raw.std(axis=0, keepdims=True), 1e-6)
    ctx_norm = (ctx_raw - ctx_mean) / ctx_std

    for start in range(win, len(rows) - seq_len + 1, seq_len):
        samples.append({
            "theta": torch.tensor(th[start : start + seq_len], dtype=torch.float32).unsqueeze(-1),
            "omega": torch.tensor(om[start : start + seq_len], dtype=torch.float32).unsqueeze(-1),
            "tau_target": torch.tensor(tau_f_est[start : start + seq_len], dtype=torch.float32).unsqueeze(-1),
            "context": torch.tensor(ctx_norm[start : start + seq_len], dtype=torch.float32).unsqueeze(-2),
            "init_theta": torch.tensor(th[start - win : start], dtype=torch.float32).unsqueeze(-1),
            "init_omega": torch.tensor(om[start - win : start], dtype=torch.float32).unsqueeze(-1),
        })

    split = max(1, int(0.7 * len(samples)))
    train_ds = samples[:split]
    val_ds = samples[split:] if split < len(samples) else samples[-1:]

    cfg = compact_sde_config(load_config("config.json"), n_joints=1, context_dim=2)
    cfg["physical"]["dt"] = dt
    cfg["physical"]["J"] = [id_res.j_eff]
    cfg["physical"]["K"] = [id_res.k_gain]
    cfg["physical"]["D"] = [id_res.d_gain]
    cfg["physical"]["tau_max"] = [max(0.2, 2.0 * float(np.max(np.abs(tau_f_est))))]

    torch.manual_seed(42)
    model = LatentSDESystem(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
    loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    sigma0_init = float(cfg["model"]["sde"]["sigma0_init"])

    for ep in range(1, epochs + 1):
        model.sigma0.fill_(sigma0_init * (1.0 - ep / epochs) ** 2)
        model.train()
        for batch in loader:
            opt.zero_grad()
            pred = rollout_friction_torque(
                model, batch["theta"], batch["omega"],
                context=batch["context"], init_theta=batch["init_theta"], init_omega=batch["init_omega"], noise=True,
            )
            loss = torch.nn.functional.mse_loss(pred, batch["tau_target"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        val_batch = next(iter(DataLoader(val_ds, batch_size=len(val_ds))))
        pred_val = rollout_friction_torque(
            model, val_batch["theta"], val_batch["omega"],
            context=val_batch["context"], init_theta=val_batch["init_theta"], init_omega=val_batch["init_omega"], noise=False,
        ).numpy().reshape(-1)
        tgt_val = val_batch["tau_target"].numpy().reshape(-1)

    diff = pred_val - tgt_val
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    var = float(np.sum((tgt_val - np.mean(tgt_val)) ** 2))
    r2 = 1.0 - float(np.sum(diff ** 2)) / max(var, 1e-12)

    axis_summary = {
        "delay_steps": id_res.delay_steps,
        "j_eff": id_res.j_eff,
        "k_t": id_res.k_t or 0.0,
        "tau_c_pos": id_res.tau_c_pos,
        "tau_s": id_res.tau_s,
        "k_gain": id_res.k_gain,
        "d_gain": id_res.d_gain,
        "axis_r2": id_res.r2_fit,
    }
    sde_summary = {"val_rmse_nm": rmse, "val_r2": r2, "n_params": sum(p.numel() for p in model.parameters())}
    return axis_summary, sde_summary


def main():
    parser = argparse.ArgumentParser(description="Banc BLDC STM32 Nucleo + X-NUCLEO-IHM16M1")
    parser.add_argument("--simulate", action="store_true", help="Simuler le moteur gimbal sans carte")
    parser.add_argument("--port", default="/dev/ttyACM0", help="Port série ST-Link Nucleo")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--out-csv", default="data/ihm16m1_log.csv")
    args = parser.parse_args()

    if args.simulate:
        rows = simulate_gimbal_telemetry(duration_s=args.duration, dt=args.dt)
    else:
        rows = read_nucleo_serial(args.port, args.baud, args.duration)
        if not rows:
            raise RuntimeError(f"Aucune donnée reçue sur {args.port}. Vérifiez le firmware UART CSV.")

    save_bench_csv(rows, args.out_csv)
    axis_summary, sde_summary = run_bench_pipeline(rows, dt=args.dt)
    print(f"Log sauvegardé -> {args.out_csv} ({len(rows)} échantillons)")
    print("Identification d'axe (IHM16M1) :", axis_summary)
    print("Validation LatentSDE compact   :", sde_summary)


if __name__ == "__main__":
    main()
