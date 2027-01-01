"""
Évaluation en boucle fermée dans MuJoCo :
Compare le suivi de trajectoire (theta vs theta_d) sur le bras 6-DoF :
  1. PD + gravité sans frottement (référence idéale)
  2. PD + gravité avec frottement non linéaire réel (Stribeck + asymétrie), sans compensation
  3. PD + gravité avec frottement réel + compensation active LatentSDESystem (boucle fermée)
"""

import copy
from typing import Dict, Tuple

import mujoco
import numpy as np
import torch

from demo_mujoco import make_reference_trajectory
from mujoco_bridge import MuJoCoArmBridge
from multijoints import LatentSDESystem, load_config


def plant_nonlinear_friction(omega: np.ndarray) -> np.ndarray:
    """Modèle de frottement non linéaire réaliste (Stribeck + visqueux + asymétrie)."""
    tau_c = np.array([3.5, 3.5, 2.5, 1.2, 0.8, 0.5], dtype=np.float64)
    tau_s = tau_c * 1.4
    v_s = 0.08
    b_visc = np.array([0.35, 0.35, 0.25, 0.12, 0.08, 0.05], dtype=np.float64)
    asym = np.where(omega >= 0.0, 1.0, 0.85)
    stribeck = tau_c + (tau_s - tau_c) * np.exp(-((omega / v_s) ** 2))
    return asym * stribeck * np.tanh(omega / 0.015) + b_visc * omega


def rollout_with_plant_friction(
    bridge: MuJoCoArmBridge,
    theta_d: np.ndarray,
    omega_d: np.ndarray,
    alpha_d: np.ndarray = None,
    compensate: bool = False,
    apply_plant_friction: bool = True,
) -> Dict[str, np.ndarray]:
    """Exécute un rollout MuJoCo en boucle fermée avec frottement physique réel sur les joints."""
    bridge.sde.eval()
    T = theta_d.shape[0]
    bridge.reset(qpos=theta_d[0], qvel=omega_d[0])
    z = torch.zeros(1, bridge.n_joints, bridge.sde.z_dim, device=bridge.device)

    theta_hist = np.zeros((T, bridge.n_joints), dtype=np.float32)
    omega_hist = np.zeros((T, bridge.n_joints), dtype=np.float32)
    tau_plant_hist = np.zeros((T, bridge.n_joints), dtype=np.float32)
    tau_comp_hist = np.zeros((T, bridge.n_joints), dtype=np.float32)

    with torch.no_grad():
        for t in range(T):
            th, om = bridge.get_state()
            tau_plant = plant_nonlinear_friction(om) if apply_plant_friction else np.zeros(bridge.n_joints)

            if compensate:
                om_t = torch.tensor(om, dtype=torch.float32, device=bridge.device).unsqueeze(0)
                tau_comp = bridge.sde.predict_friction(z, om_t).squeeze(0).cpu().numpy()
            else:
                tau_comp = np.zeros(bridge.n_joints)

            theta_hist[t] = th
            omega_hist[t] = om
            tau_plant_hist[t] = tau_plant
            tau_comp_hist[t] = tau_comp

            if t < T - 1:
                tau_cmd = bridge.K_np * (theta_d[t] - th) + bridge.D_np * (omega_d[t] - om)
                if alpha_d is not None:
                    tau_cmd = tau_cmd + bridge.get_mass_matrix() @ alpha_d[t]
                tau_ctrl = tau_cmd + tau_comp - tau_plant + bridge.mj_data.qfrc_bias[bridge.qvel_ids]
                bridge.mj_data.ctrl[bridge.act_ids] = tau_ctrl
                mujoco.mj_step(bridge.mj_model, bridge.mj_data)

                _, om_new = bridge.get_state()
                if compensate:
                    om_new_t = torch.tensor(om_new, dtype=torch.float32, device=bridge.device).unsqueeze(0)
                    z = bridge.sde.latent_step(z, om_new_t, noise=False)

    return {
        "theta": theta_hist,
        "omega": omega_hist,
        "tau_plant": tau_plant_hist,
        "tau_comp": tau_comp_hist,
    }


def train_compensator_on_excitation(
    model: LatentSDESystem,
    bridge: MuJoCoArmBridge,
    n_steps: int = 800,
    epochs: int = 20,
) -> None:
    """Entraîne LatentSDESystem sur une trajectoire d'excitation séparée dans MuJoCo."""
    theta_ex, omega_ex = make_reference_trajectory(n_steps=n_steps, dt=float(model.h), n_joints=model.n_joints)
    hist_ex = rollout_with_plant_friction(bridge, theta_ex, omega_ex, compensate=False, apply_plant_friction=True)

    th_t = torch.tensor(hist_ex["theta"], dtype=torch.float32).unsqueeze(0)
    om_t = torch.tensor(hist_ex["omega"], dtype=torch.float32).unsqueeze(0)
    tau_tgt = torch.tensor(hist_ex["tau_plant"], dtype=torch.float32).unsqueeze(0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        z = model.encode_window(th_t[:, :1], om_t[:, :1])
        preds = []
        for t in range(n_steps):
            preds.append(model.predict_friction(z, om_t[:, t]))
            if t < n_steps - 1:
                z = model.latent_step(z, om_t[:, t + 1], noise=True)
        loss = torch.nn.functional.mse_loss(torch.stack(preds, dim=1), tau_tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


def tracking_metrics(theta: np.ndarray, theta_d: np.ndarray) -> Dict[str, float]:
    err = theta - theta_d
    return {
        "rmse_rad": float(np.sqrt(np.mean(err ** 2))),
        "mae_rad": float(np.mean(np.abs(err))),
        "max_rad": float(np.max(np.abs(err))),
    }


def run_closed_loop_benchmark(epochs: int = 25) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    cfg = copy.deepcopy(load_config("config.json"))
    cfg["physical"]["tau_max"] = [6.0, 6.0, 4.5, 2.5, 1.5, 1.0]
    torch.manual_seed(42)
    model = LatentSDESystem(cfg)
    bridge = MuJoCoArmBridge(model, xml_path="assets/arm_6dof.xml")

    train_compensator_on_excitation(model, bridge, n_steps=600, epochs=epochs)

    # Trajectoire de test à vitesse modérée (0.25–0.5 Hz) où le frottement domine le suivi PD
    dt = cfg["physical"]["dt"]
    n_steps = 800
    t = np.arange(n_steps, dtype=np.float32) * dt
    freqs = np.array([0.25, 0.30, 0.35, 0.40, 0.45, 0.50], dtype=np.float32)
    amps = np.array([0.5, 0.45, 0.45, 0.35, 0.3, 0.25], dtype=np.float32)
    phase = 2.0 * np.pi * t[:, None] * freqs[None, :] + 0.4
    w = 2.0 * np.pi * freqs[None, :]
    theta_test = amps[None, :] * np.sin(phase)
    omega_test = amps[None, :] * w * np.cos(phase)
    alpha_test = -amps[None, :] * (w ** 2) * np.sin(phase)

    hist_ideal = rollout_with_plant_friction(bridge, theta_test, omega_test, alpha_d=alpha_test, compensate=False, apply_plant_friction=False)
    hist_nocomp = rollout_with_plant_friction(bridge, theta_test, omega_test, alpha_d=alpha_test, compensate=False, apply_plant_friction=True)
    hist_comp = rollout_with_plant_friction(bridge, theta_test, omega_test, alpha_d=alpha_test, compensate=True, apply_plant_friction=True)

    return (
        tracking_metrics(hist_ideal["theta"], theta_test),
        tracking_metrics(hist_nocomp["theta"], theta_test),
        tracking_metrics(hist_comp["theta"], theta_test),
        tracking_metrics(hist_nocomp["theta"], hist_ideal["theta"]),
        tracking_metrics(hist_comp["theta"], hist_ideal["theta"]),
    )


if __name__ == "__main__":
    m_ideal, m_nocomp, m_comp, f_nocomp, f_comp = run_closed_loop_benchmark(epochs=40)
    print("1. Idéal (PD sans frottement)       :", m_ideal)
    print("2. Non compensé (PD + frott.)       :", m_nocomp)
    print("3. Compensé (PD + LatentSDE)        :", m_comp)
    print("4. Écart vs idéal (sans comp.)      :", f_nocomp)
    print("5. Écart vs idéal (avec comp. SDE)  :", f_comp)
    gain = 100.0 * (f_nocomp["rmse_rad"] - f_comp["rmse_rad"]) / f_nocomp["rmse_rad"]
    print(f"Réduction erreur de frottement      : {gain:.1f}%")
