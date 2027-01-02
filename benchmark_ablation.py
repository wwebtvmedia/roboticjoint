"""
Rigorous Ablation, Out-of-Distribution Regime & Latency Benchmark on TL-GMS:
  1. Direct Baselines on identical J2 splits (J2_validation + J2_robot_trial):
       - Coulomb + Viscous (2-param linear least squares)
       - Asymmetric Stribeck + Thermal/Load (nonlinear least squares / Adam)
       - Stateless MLP (same width, no Latent SDE state z_t)
       - LatentSDESystem (saved checkpoint: checkpoints/best_tlgms_torque.pt)
  2. Normalized Metrics: NRMSE (% of target range and % of peak |target|).
  3. OOD Regime Breakdown:
       - Zero-crossing / low-velocity (|omega| < 0.1 rad/s)
       - Cold vs. Warm temperature (median split)
       - High vs. Low gravity load (median |load| split)
  4. Blind J3 Held-Out Runs (train on first 70% of J3_train.csv runs, test on last 30%).
  5. Single-step CPU inference latency (us/step) for LatentSDESystem.
"""

import io
import time
import zipfile
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from multijoints import LatentSDESystem
from train_real_data import (
    _parse_tlgms_torque_csv,
    load_tlgms_torque_dataset,
    rollout_friction_torque,
)


def compute_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    diff = pred - target
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    var = float(np.sum((target - np.mean(target)) ** 2))
    r2 = 1.0 - float(np.sum(diff ** 2)) / max(var, 1e-12)
    ptp = float(np.max(target) - np.min(target))
    peak = float(np.max(np.abs(target)))
    return {
        "rmse_nm": rmse,
        "mae_nm": mae,
        "r2": r2,
        "nrmse_range_pct": 100.0 * rmse / max(ptp, 1e-9),
        "nrmse_peak_pct": 100.0 * rmse / max(peak, 1e-9),
    }


def _flatten_samples(samples: List[Dict[str, torch.Tensor]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    th = torch.cat([s["theta"] for s in samples], dim=0).numpy().reshape(-1)
    om = torch.cat([s["omega"] for s in samples], dim=0).numpy().reshape(-1)
    ctx = torch.cat([s["context"] for s in samples], dim=0).numpy().reshape(-1, 2)
    tau = torch.cat([s["tau_target"] for s in samples], dim=0).numpy().reshape(-1)
    return th, om, ctx, tau


def fit_coulomb_viscous(om: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Fits tau = w0 * sign(omega) + w1 * omega via least squares."""
    X = np.column_stack([np.sign(om), om])
    w, _, _, _ = np.linalg.lstsq(X, tau, rcond=None)
    return w


def predict_coulomb_viscous(w: np.ndarray, om: np.ndarray) -> np.ndarray:
    return w[0] * np.sign(om) + w[1] * om


def fit_stribeck_thermal(om: np.ndarray, ctx: np.ndarray, tau: np.ndarray, steps: int = 400) -> Dict[str, float]:
    """Fits asymmetric Stribeck + viscous + linear thermal/load baseline."""
    om_t = torch.tensor(om, dtype=torch.float32)
    ctx_t = torch.tensor(ctx, dtype=torch.float32)
    tau_t = torch.tensor(tau, dtype=torch.float32)

    tau_c_pos = nn.Parameter(torch.tensor(2.0))
    tau_c_neg = nn.Parameter(torch.tensor(2.0))
    tau_s = nn.Parameter(torch.tensor(2.5))
    v_s = nn.Parameter(torch.tensor(0.1))
    b_visc = nn.Parameter(torch.tensor(0.2))
    w_ctx = nn.Parameter(torch.zeros(2))
    bias = nn.Parameter(torch.tensor(0.0))

    opt = torch.optim.Adam([tau_c_pos, tau_c_neg, tau_s, v_s, b_visc, w_ctx, bias], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        tc = torch.where(om_t >= 0.0, tau_c_pos, tau_c_neg)
        pred = (tc + (tau_s - tc) * torch.exp(-((om_t / (v_s.abs() + 1e-3)) ** 2))) * torch.tanh(om_t / 0.02)
        pred = pred + b_visc * om_t + (ctx_t @ w_ctx) + bias
        loss = torch.nn.functional.mse_loss(pred, tau_t)
        loss.backward()
        opt.step()

    return {
        "tau_c_pos": float(tau_c_pos.item()),
        "tau_c_neg": float(tau_c_neg.item()),
        "tau_s": float(tau_s.item()),
        "v_s": float(v_s.abs().item() + 1e-3),
        "b_visc": float(b_visc.item()),
        "w_ctx": w_ctx.detach().numpy(),
        "bias": float(bias.item()),
    }


def predict_stribeck_thermal(p: Dict, om: np.ndarray, ctx: np.ndarray) -> np.ndarray:
    tc = np.where(om >= 0.0, p["tau_c_pos"], p["tau_c_neg"])
    s = (tc + (p["tau_s"] - tc) * np.exp(-((om / p["v_s"]) ** 2))) * np.tanh(om / 0.02)
    return s + p["b_visc"] * om + ctx @ p["w_ctx"] + p["bias"]


def fit_stateless_mlp(th: np.ndarray, om: np.ndarray, ctx: np.ndarray, tau: np.ndarray, epochs: int = 25) -> nn.Module:
    """Fits a stateless MLP on (theta, omega, temp, load) without Latent SDE memory."""
    X = torch.tensor(np.column_stack([th, om, ctx]), dtype=torch.float32)
    y = torch.tensor(tau[:, None], dtype=torch.float32)
    mlp = nn.Sequential(
        nn.Linear(4, 48),
        nn.SiLU(),
        nn.Linear(48, 48),
        nn.SiLU(),
        nn.Linear(48, 1),
    )
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-3)
    ds = torch.utils.data.TensorDataset(X, y)
    loader = DataLoader(ds, batch_size=2048, shuffle=True)
    mlp.train()
    for _ in range(epochs):
        for bx, by in loader:
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(mlp(bx), by)
            loss.backward()
            opt.step()
    mlp.eval()
    return mlp


class LuGreThermal(nn.Module):
    """Modèle dynamique de LuGre avec termes thermique et de charge."""

    def __init__(self, dt: float = 1.0 / 30.0):
        super().__init__()
        self.h = dt
        self.raw_sigma0 = nn.Parameter(torch.tensor(2.5))
        self.raw_sigma1 = nn.Parameter(torch.tensor(-0.5))
        self.raw_sigma2 = nn.Parameter(torch.tensor(-1.0))
        self.raw_tc_pos = nn.Parameter(torch.tensor(1.0))
        self.raw_tc_neg = nn.Parameter(torch.tensor(1.0))
        self.raw_ts = nn.Parameter(torch.tensor(1.3))
        self.raw_vs = nn.Parameter(torch.tensor(-2.0))
        self.w_ctx = nn.Parameter(torch.zeros(2))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, omega: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        # omega: (B, T, 1), context: (B, T, 1, 2)
        s0 = torch.nn.functional.softplus(self.raw_sigma0) + 1.0
        s1 = torch.nn.functional.softplus(self.raw_sigma1)
        s2 = torch.nn.functional.softplus(self.raw_sigma2)
        tc_pos = torch.nn.functional.softplus(self.raw_tc_pos) + 0.1
        tc_neg = torch.nn.functional.softplus(self.raw_tc_neg) + 0.1
        ts = torch.nn.functional.softplus(self.raw_ts) + 0.1
        vs = torch.nn.functional.softplus(self.raw_vs) + 1e-2

        B, T, _ = omega.shape
        z = torch.zeros(B, 1, dtype=omega.dtype, device=omega.device)
        preds = []
        for t in range(T):
            om = omega[:, t]
            tc = torch.where(om >= 0.0, tc_pos, tc_neg)
            g = tc + (ts - tc) * torch.exp(-((om / vs) ** 2))
            z_next = (z + self.h * om) / (1.0 + self.h * s0 * om.abs() / g.clamp_min(1e-3))
            dz = (z_next - z) / self.h
            tau = s0 * z_next + s1 * dz + s2 * om + (context[:, t, 0, :] @ self.w_ctx).unsqueeze(-1) + self.bias
            preds.append(tau)
            z = z_next
        return torch.stack(preds, dim=1)


def fit_lugre_thermal(samples: List[Dict[str, torch.Tensor]], epochs: int = 15) -> LuGreThermal:
    model = LuGreThermal()
    loader = DataLoader(samples, batch_size=16, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-2, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        for batch in loader:
            opt.zero_grad()
            pred = model(batch["omega"], batch["context"])
            loss = torch.nn.functional.mse_loss(pred, batch["tau_target"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model


class GRUBaseline(nn.Module):
    """Baseline temporelle GRU pure sur (theta, omega, temperature, load)."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.gru = nn.GRU(input_size=4, hidden_size=hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(
        self,
        theta: torch.Tensor,
        omega: torch.Tensor,
        context: torch.Tensor,
        init_theta: torch.Tensor = None,
        init_omega: torch.Tensor = None,
    ) -> torch.Tensor:
        x = torch.cat([theta, omega, context.squeeze(-2)], dim=-1)
        h0 = None
        if init_theta is not None and init_omega is not None:
            ctx0 = context[:, :1, 0, :].expand(-1, init_theta.shape[1], -1)
            x_init = torch.cat([init_theta, init_omega, ctx0], dim=-1)
            _, h0 = self.gru(x_init)
        out, _ = self.gru(x, h0)
        return self.head(out)


def fit_gru_baseline(samples: List[Dict[str, torch.Tensor]], epochs: int = 15) -> GRUBaseline:
    torch.manual_seed(42)
    model = GRUBaseline(hidden=32)
    loader = DataLoader(samples, batch_size=8, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    model.train()
    for _ in range(epochs):
        for batch in loader:
            opt.zero_grad()
            pred = model(
                batch["theta"], batch["omega"], batch["context"],
                init_theta=batch.get("init_theta"), init_omega=batch.get("init_omega"),
            )
            loss = torch.nn.functional.mse_loss(pred, batch["tau_target"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict_seq_model_flat(model: nn.Module, samples: List[Dict[str, torch.Tensor]], kind: str) -> np.ndarray:
    loader = DataLoader(samples, batch_size=max(1, len(samples)), shuffle=False)
    preds = []
    for batch in loader:
        if kind == "lugre":
            p = model(batch["omega"], batch["context"])
        else:
            p = model(
                batch["theta"], batch["omega"], batch["context"],
                init_theta=batch.get("init_theta"), init_omega=batch.get("init_omega"),
            )
        preds.append(p.numpy().reshape(-1))
    return np.concatenate(preds, axis=0)


@torch.no_grad()
def predict_sde_flat(model: LatentSDESystem, samples: List[Dict[str, torch.Tensor]]) -> np.ndarray:
    model.eval()
    loader = DataLoader(samples, batch_size=max(1, len(samples)), shuffle=False)
    preds = []
    for batch in loader:
        p = rollout_friction_torque(
            model,
            batch["theta"],
            batch["omega"],
            context=batch.get("context"),
            init_theta=batch.get("init_theta"),
            init_omega=batch.get("init_omega"),
            noise=False,
        )
        preds.append(p.numpy().reshape(-1))
    return np.concatenate(preds, axis=0)


@torch.no_grad()
def benchmark_inference_latency(model: LatentSDESystem, n_iters: int = 2000) -> float:
    """Returns per-step inference latency (us/step) for batch=1 on CPU."""
    model.eval()
    z = torch.zeros(1, 1, model.z_dim)
    om = torch.tensor([[0.5]])
    ctx = torch.zeros(1, 1, 2) if model.decoder.context_dim > 0 else None

    for _ in range(200):
        _ = model.predict_friction(z, om, joint_count=1, context=ctx)
        z = model.latent_step(z, om, noise=False, context=ctx)

    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = model.predict_friction(z, om, joint_count=1, context=ctx)
        z = model.latent_step(z, om, noise=False, context=ctx)
    elapsed_s = time.perf_counter() - t0
    return (elapsed_s / n_iters) * 1e6


def main():
    zip_path = "data/TL-GMS_dataset.zip"
    train_ds, val_ds = load_tlgms_torque_dataset(zip_path, joint="q2")

    # Also load J2_robot_trial.csv with exact same normalization
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open("J2_train.csv") as raw:
            raw_train = _parse_tlgms_torque_csv(
                io.TextIOWrapper(raw, encoding="utf-8", errors="replace"),
                seq_len=150, window=64, max_samples=600,
            )
        with zf.open("J2_robot_trial.csv") as raw:
            trial_ds = _parse_tlgms_torque_csv(
                io.TextIOWrapper(raw, encoding="utf-8", errors="replace"),
                seq_len=150, window=64, max_samples=None,
            )

    ctx_cat = torch.cat([s["context"] for s in raw_train], dim=0)
    mean = ctx_cat.mean(dim=0, keepdim=True)
    std = ctx_cat.std(dim=0, keepdim=True).clamp_min(1e-6)
    for s in trial_ds:
        s["context"] = (s["context"] - mean) / std

    th_tr, om_tr, ctx_tr, tau_tr = _flatten_samples(train_ds)
    th_val, om_val, ctx_val, tau_val = _flatten_samples(val_ds)
    th_rt, om_rt, ctx_rt, tau_rt = _flatten_samples(trial_ds)

    # Fit baselines on J2_train
    w_cv = fit_coulomb_viscous(om_tr, tau_tr)
    p_st = fit_stribeck_thermal(om_tr, ctx_tr, tau_tr)
    mlp = fit_stateless_mlp(th_tr, om_tr, ctx_tr, tau_tr)
    lugre = fit_lugre_thermal(train_ds, epochs=15)
    gru = fit_gru_baseline(train_ds, epochs=15)

    ckpt = torch.load("checkpoints/best_tlgms_torque.pt", map_location="cpu")
    sde_model = LatentSDESystem(ckpt["config"])
    sde_model.load_state_dict(ckpt["model_state_dict"])

    print("=== 1. J2_validation.csv Ablation ===")
    with torch.no_grad():
        mlp_val = mlp(torch.tensor(np.column_stack([th_val, om_val, ctx_val]), dtype=torch.float32)).numpy().reshape(-1)
    lugre_val = predict_seq_model_flat(lugre, val_ds, "lugre")
    gru_val = predict_seq_model_flat(gru, val_ds, "gru")
    sde_val = predict_sde_flat(sde_model, val_ds)
    for name, pred in [
        ("Coulomb + Viscous", predict_coulomb_viscous(w_cv, om_val)),
        ("Stribeck + Temp/Load", predict_stribeck_thermal(p_st, om_val, ctx_val)),
        ("LuGre + Temp/Load", lugre_val),
        ("Stateless MLP", mlp_val),
        ("GRU (32-hidden)", gru_val),
        ("LatentSDE (Ours)", sde_val),
    ]:
        print(f"  {name:22s}: {compute_metrics(pred, tau_val)}")

    print("\n=== 2. J2_robot_trial.csv (Unfiltered Real-Time, 54,900 pts) Ablation ===")
    with torch.no_grad():
        mlp_rt = mlp(torch.tensor(np.column_stack([th_rt, om_rt, ctx_rt]), dtype=torch.float32)).numpy().reshape(-1)
    lugre_rt = predict_seq_model_flat(lugre, trial_ds, "lugre")
    gru_rt = predict_seq_model_flat(gru, trial_ds, "gru")
    sde_rt = predict_sde_flat(sde_model, trial_ds)
    for name, pred in [
        ("Coulomb + Viscous", predict_coulomb_viscous(w_cv, om_rt)),
        ("Stribeck + Temp/Load", predict_stribeck_thermal(p_st, om_rt, ctx_rt)),
        ("LuGre + Temp/Load", lugre_rt),
        ("Stateless MLP", mlp_rt),
        ("GRU (32-hidden)", gru_rt),
        ("LatentSDE (Ours)", sde_rt),
    ]:
        print(f"  {name:22s}: {compute_metrics(pred, tau_rt)}")

    print("\n=== 3. J2_validation.csv OOD Regime Breakdown (LatentSDE vs Stribeck) ===")
    pred_st_val = predict_stribeck_thermal(p_st, om_val, ctx_val)
    masks = {
        "Zero-crossing (|v|<0.1)": np.abs(om_val) < 0.1,
        "High-speed (|v|>=0.1)": np.abs(om_val) >= 0.1,
        "Cold (temp < median)": ctx_val[:, 0] < np.median(ctx_val[:, 0]),
        "Warm (temp >= median)": ctx_val[:, 0] >= np.median(ctx_val[:, 0]),
        "High |load| (>= median)": np.abs(ctx_val[:, 1]) >= np.median(np.abs(ctx_val[:, 1])),
    }
    for rname, m in masks.items():
        m_sde = compute_metrics(sde_val[m], tau_val[m])
        m_str = compute_metrics(pred_st_val[m], tau_val[m])
        print(f"  {rname:26s}: SDE RMSE={m_sde['rmse_nm']:.4f} (R2={m_sde['r2']:.4f}) | Stribeck RMSE={m_str['rmse_nm']:.4f} (R2={m_str['r2']:.4f})")

    print("\n=== 4. True Blind J3 Held-Out Split (train on first 70% of J3_train runs, test on last 30%) ===")
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open("J3_train.csv") as raw:
            j3_all = _parse_tlgms_torque_csv(
                io.TextIOWrapper(raw, encoding="utf-8", errors="replace"),
                seq_len=150, window=64, max_samples=None, joint_col_name="q3",
            )
    split = int(0.7 * len(j3_all))
    j3_train_sub = j3_all[:split]
    j3_blind = j3_all[split:]
    j3_ctx_cat = torch.cat([s["context"] for s in j3_train_sub], dim=0)
    j3_mean = j3_ctx_cat.mean(dim=0, keepdim=True)
    j3_std = j3_ctx_cat.std(dim=0, keepdim=True).clamp_min(1e-6)
    for s in j3_train_sub + j3_blind:
        s["context"] = (s["context"] - j3_mean) / j3_std

    from multijoints import load_config
    from train_real_data import make_stable_config
    cfg_j3 = make_stable_config(load_config("config.json"), dt=1.0 / 30.0, n_joints=1)
    cfg_j3["physical"]["tau_max"] = [12.0]
    cfg_j3["model"]["decoder"]["context_dim"] = 2
    torch.manual_seed(42)
    sde_j3 = LatentSDESystem(cfg_j3)
    opt_j3 = torch.optim.AdamW(sde_j3.parameters(), lr=3e-3, weight_decay=1e-3)
    j3_loader = DataLoader(j3_train_sub, batch_size=8, shuffle=True)
    for _ in range(15):
        sde_j3.train()
        for batch in j3_loader:
            opt_j3.zero_grad()
            pred = rollout_friction_torque(
                sde_j3, batch["theta"], batch["omega"],
                context=batch["context"], init_theta=batch["init_theta"], init_omega=batch["init_omega"], noise=True,
            )
            loss = torch.nn.functional.mse_loss(pred, batch["tau_target"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sde_j3.parameters(), 1.0)
            opt_j3.step()

    pred_j3_blind = predict_sde_flat(sde_j3, j3_blind)
    _, _, _, tau_j3_blind = _flatten_samples(j3_blind)
    print(f"  J3 blind held-out ({len(j3_blind)} seg., never seen in training): {compute_metrics(pred_j3_blind, tau_j3_blind)}")

    lat_us = benchmark_inference_latency(sde_model)
    print(f"\n=== 5. Single-Step CPU Inference Latency: {lat_us:.2f} us/step ===")


if __name__ == "__main__":
    main()
