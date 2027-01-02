"""
Identification complète d'axe moteur (inspirée des approches physiques lisibles) :
  1. Retard pur (delay en pas et ms) par corrélation croisée commande -> accélération.
  2. Inertie effective J_eff [kg·m²] et constante de couple K_t [N·m/A] (optionnel).
  3. 6 paramètres lisibles de Stribeck / Hersey :
       (tau_c_pos, tau_c_neg, tau_s, v_s, b_visc, c_temp)
  4. Auto-réglage des gains PD (K, D) à amortissement critique (zeta = 1.0)
     respectant les bornes de stabilité d'Euler symplectique.
  5. Configuration compacte LatentSDESystem (~3 400 paramètres au lieu de 25 130).
"""

import copy
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn


@dataclass
class AxisIdentificationResult:
    delay_steps: int
    delay_s: float
    j_eff: float
    k_t: Optional[float]
    tau_c_pos: float
    tau_c_neg: float
    tau_s: float
    v_s: float
    b_visc: float
    c_temp: float
    k_gain: float
    d_gain: float
    r2_fit: float
    rmse_nm: float


def estimate_delay(
    tau_cmd: np.ndarray,
    omega: np.ndarray,
    qdd: np.ndarray,
    max_lag: int = 12,
) -> int:
    """Estime le retard pur (en pas >= 0) en minimisant l'erreur du modèle dynamique linéaire."""
    n = len(tau_cmd)
    best_lag = 0
    best_mse = np.inf
    sign_om = np.tanh(omega / 0.02)
    for lag in range(0, min(max_lag + 1, n // 4)):
        y = tau_cmd[: n - lag] if lag > 0 else tau_cmd
        X = np.column_stack([qdd[lag:], sign_om[lag:], omega[lag:]])
        w, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        mse = float(np.mean((X @ w - y) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_lag = lag
    return best_lag


def auto_tune_pd(
    j_eff: float,
    dt: float,
    omega_n: float = 18.0,
    zeta: float = 1.0,
) -> Dict[str, float]:
    """
    Calcule (K, D) par placement de pôles à amortissement critique,
    bornés pour garantir la stabilité d'Euler symplectique (h*D/J < 1.5, h^2*K/J < 2.0).
    """
    k_raw = j_eff * (omega_n ** 2)
    d_raw = 2.0 * zeta * j_eff * omega_n
    k_max = 1.8 * j_eff / (dt ** 2)
    d_max = 1.4 * j_eff / dt
    return {
        "K": float(min(k_raw, k_max)),
        "D": float(min(d_raw, d_max)),
    }


def compact_sde_config(base_cfg: dict, n_joints: int = 1, context_dim: int = 2) -> dict:
    """Retourne une config LatentSDESystem compacte (~3 400 paramètres vs ~25 130)."""
    cfg = copy.deepcopy(base_cfg)
    cfg["physical"]["n_joints"] = n_joints
    for key in ("J", "K", "D", "tau_max"):
        val = cfg["physical"][key]
        if isinstance(val, list):
            cfg["physical"][key] = (val + [val[-1]] * n_joints)[:n_joints]
    cfg["model"]["window"] = 32
    cfg["model"]["encoder"]["hidden"] = 32
    cfg["model"]["drift"]["hidden"] = 24
    cfg["model"]["decoder"]["hidden"] = 16
    cfg["model"]["decoder"]["context_dim"] = context_dim
    return cfg


def identify_axis_parameters(
    theta: np.ndarray,
    omega: np.ndarray,
    tau_cmd: np.ndarray,
    dt: float,
    current: Optional[np.ndarray] = None,
    temperature: Optional[np.ndarray] = None,
    omega_n: float = 18.0,
    zeta: float = 1.0,
    fit_steps: int = 350,
) -> AxisIdentificationResult:
    """
    Identifie automatiquement retard, J_eff, K_t, 6 paramètres de Stribeck/Hersey,
    et calcule les gains PD auto-réglés (K, D).
    """
    th = np.asarray(theta, dtype=np.float64).reshape(-1)
    om = np.asarray(omega, dtype=np.float64).reshape(-1)
    tau = np.asarray(tau_cmd, dtype=np.float64).reshape(-1)
    qdd = np.gradient(om, dt)

    k_t: Optional[float] = None
    if current is not None:
        cur = np.asarray(current, dtype=np.float64).reshape(-1)
        denom = float(np.dot(cur, cur))
        if denom > 1e-12:
            k_t = float(np.dot(cur, tau) / denom)

    delay_steps = estimate_delay(tau, om, qdd)
    if delay_steps > 0:
        tau_al = tau[:-delay_steps]
        om_al = om[delay_steps:]
        qdd_al = qdd[delay_steps:]
        temp_al = np.asarray(temperature, dtype=np.float64).reshape(-1)[delay_steps:] if temperature is not None else np.zeros_like(om_al)
    else:
        tau_al, om_al, qdd_al = tau, om, qdd
        temp_al = np.asarray(temperature, dtype=np.float64).reshape(-1) if temperature is not None else np.zeros_like(om_al)

    temp_centered = temp_al - np.mean(temp_al)

    # Optimisation conjointe de J_eff et des 6 paramètres Stribeck/Hersey
    om_t = torch.tensor(om_al, dtype=torch.float32)
    qdd_t = torch.tensor(qdd_al, dtype=torch.float32)
    tau_t = torch.tensor(tau_al, dtype=torch.float32)
    temp_t = torch.tensor(temp_centered, dtype=torch.float32)

    tau_scale = max(float(np.std(tau_al)), 1e-3)
    qdd_scale = max(float(np.std(qdd_al)), 1e-3)
    j_init = max(0.3 * tau_scale / qdd_scale, 1e-4)
    tc_init = max(0.4 * tau_scale, 1e-3)

    def _inv_sp(x: float) -> float:
        return float(np.log(np.expm1(max(x, 1e-5))))

    raw_j = nn.Parameter(torch.tensor(_inv_sp(j_init), dtype=torch.float32))
    raw_tc_pos = nn.Parameter(torch.tensor(_inv_sp(tc_init), dtype=torch.float32))
    raw_tc_neg = nn.Parameter(torch.tensor(_inv_sp(tc_init), dtype=torch.float32))
    raw_ts = nn.Parameter(torch.tensor(_inv_sp(tc_init * 1.2), dtype=torch.float32))
    raw_vs = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))
    raw_b = nn.Parameter(torch.tensor(_inv_sp(0.05 * tc_init), dtype=torch.float32))
    c_temp = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    opt = torch.optim.Adam([raw_j, raw_tc_pos, raw_tc_neg, raw_ts, raw_vs, raw_b, c_temp], lr=0.05)
    for _ in range(fit_steps):
        opt.zero_grad()
        j_eff = torch.nn.functional.softplus(raw_j) + 1e-4
        tc_p = torch.nn.functional.softplus(raw_tc_pos)
        tc_n = torch.nn.functional.softplus(raw_tc_neg)
        ts = torch.nn.functional.softplus(raw_ts)
        vs = torch.nn.functional.softplus(raw_vs) + 1e-2
        b_v = torch.nn.functional.softplus(raw_b)

        tc = torch.where(om_t >= 0.0, tc_p, tc_n)
        tau_f = (tc + (ts - tc) * torch.exp(-((om_t / vs) ** 2))) * torch.tanh(om_t / 0.02) + b_v * om_t + c_temp * temp_t
        pred = j_eff * qdd_t + tau_f
        loss = torch.nn.functional.mse_loss(pred, tau_t)
        loss.backward()
        opt.step()

    with torch.no_grad():
        j_val = float((torch.nn.functional.softplus(raw_j) + 1e-4).item())
        tc_p_val = float(torch.nn.functional.softplus(raw_tc_pos).item())
        tc_n_val = float(torch.nn.functional.softplus(raw_tc_neg).item())
        ts_val = float(torch.nn.functional.softplus(raw_ts).item())
        vs_val = float((torch.nn.functional.softplus(raw_vs) + 1e-2).item())
        b_val = float(torch.nn.functional.softplus(raw_b).item())
        ct_val = float(c_temp.item())

        tc = torch.where(om_t >= 0.0, tc_p_val, tc_n_val)
        tau_f = (tc + (ts_val - tc) * torch.exp(-((om_t / vs_val) ** 2))) * torch.tanh(om_t / 0.02) + b_val * om_t + ct_val * temp_t
        pred = j_val * qdd_t + tau_f
        err = (pred - tau_t).numpy()
        rmse = float(np.sqrt(np.mean(err ** 2)))
        var = float(np.sum((tau_al - np.mean(tau_al)) ** 2))
        r2 = 1.0 - float(np.sum(err ** 2)) / max(var, 1e-12)

    gains = auto_tune_pd(j_val, dt=dt, omega_n=omega_n, zeta=zeta)
    return AxisIdentificationResult(
        delay_steps=delay_steps,
        delay_s=delay_steps * dt,
        j_eff=j_val,
        k_t=k_t,
        tau_c_pos=tc_p_val,
        tau_c_neg=tc_n_val,
        tau_s=ts_val,
        v_s=vs_val,
        b_visc=b_val,
        c_temp=ct_val,
        k_gain=gains["K"],
        d_gain=gains["D"],
        r2_fit=r2,
        rmse_nm=rmse,
    )


if __name__ == "__main__":
    # Démo rapide sur axe synthétique avec retard 1 pas, J=0.045, Stribeck + K_t
    dt = 0.01
    t = np.arange(800) * dt
    th = 0.8 * np.sin(2.0 * np.pi * 0.6 * t) + 0.3 * np.sin(2.0 * np.pi * 1.5 * t)
    om = np.gradient(th, dt)
    qdd = np.gradient(om, dt)
    tau_f = (1.1 + 0.4 * np.exp(-((om / 0.08) ** 2))) * np.tanh(om / 0.02) + 0.15 * om
    tau_ideal = 0.045 * qdd + tau_f
    tau_cmd = np.roll(tau_ideal, -1)
    tau_cmd[-1] = tau_ideal[-1]
    res = identify_axis_parameters(th, om, tau_cmd, dt=dt, current=tau_cmd / 0.39)
    print("Axis Identification Demo:", res)
