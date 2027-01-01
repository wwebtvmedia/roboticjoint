"""
Démo bout-en-bout : Bras robotique 6-DoF dans MuJoCo + LatentSDESystem.

1. Génère une trajectoire de référence multi-joints (sinusoïdes couplées).
2. Exécute un rollout dans MuJoCo (PD + gravité + Latent SDE).
3. Vérifie le pipeline d'entraînement PyTorch sur une trajectoire MuJoCo.
4. Sauvegarde les graphiques de comparaison dans checkpoints/.
"""

import os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from multijoints import (
    LatentSDESystem,
    load_config,
    plot_latent_and_friction,
    plot_trajectory_comparison,
    track_gap_segments,
    train_one_epoch,
)
from mujoco_bridge import MuJoCoArmBridge


def make_reference_trajectory(n_steps: int = 1000, dt: float = 0.002, n_joints: int = 6):
    t = np.arange(n_steps, dtype=np.float32) * dt
    freqs = np.array([0.5, 0.7, 0.9, 1.1, 1.3, 1.5][:n_joints], dtype=np.float32)
    amps = np.array([0.6, 0.5, 0.5, 0.4, 0.4, 0.3][:n_joints], dtype=np.float32)

    phase = 2.0 * np.pi * t[:, None] * freqs[None, :]
    theta_d = amps[None, :] * np.sin(phase)
    omega_d = amps[None, :] * (2.0 * np.pi * freqs[None, :]) * np.cos(phase)
    return theta_d, omega_d


def main():
    os.makedirs("checkpoints", exist_ok=True)
    cfg = load_config("config.json")
    device = cfg["hardware"]["device"] if torch.cuda.is_available() else "cpu"

    sde_model = LatentSDESystem(cfg).to(device)
    bridge = MuJoCoArmBridge(sde_model, xml_path="assets/arm_6dof.xml", device=device)

    theta_d, omega_d = make_reference_trajectory(
        n_steps=750, dt=cfg["physical"]["dt"], n_joints=cfg["physical"]["n_joints"]
    )

    print("1. Rollout MuJoCo (PD + gravité sans friction SDE)...")
    hist_pd = bridge.rollout(theta_d, omega_d, friction_mode="none", use_gravity_comp=True)

    print("2. Rollout MuJoCo (PD + gravité + friction Latent SDE)...")
    hist_sde = bridge.rollout(theta_d, omega_d, friction_mode="simulate", use_gravity_comp=True)

    metrics = track_gap_segments(
        torch.tensor(hist_sde["theta"]),
        torch.tensor(theta_d),
        torch.tensor(omega_d),
    )
    print("   Métriques suivi vs référence :", metrics)

    # 3. Mini test d'entraînement PyTorch à partir des données MuJoCo
    print("3. Test rapide d'entraînement LatentSDESystem sur trajectoire MuJoCo...")
    ds = [
        {
            "theta": torch.tensor(hist_pd["theta"], dtype=torch.float32),
            "theta_d": torch.tensor(theta_d, dtype=torch.float32),
            "omega_d": torch.tensor(omega_d, dtype=torch.float32),
        }
    ]
    loader = DataLoader(ds, batch_size=1)
    optimizer = torch.optim.AdamW(sde_model.parameters(), lr=cfg["training"]["learning_rate"])
    for ep in range(1, 3):
        loss = train_one_epoch(sde_model, loader, optimizer, device)
        print(f"   Epoch {ep} | train track_gap = {loss:.6f}")

    # 4. Visualisation (joint 1 = épaule)
    fig1 = plot_trajectory_comparison(
        theta_d, hist_sde["theta"], omega_d=omega_d, joint_idx=1, title="MuJoCo 6-DoF"
    )
    fig1.savefig("checkpoints/demo_trajectory_j1.png", dpi=150)

    fig2 = plot_latent_and_friction(
        hist_sde["z"], hist_sde["tau_f"], omega=hist_sde["omega"], joint_idx=1
    )
    fig2.savefig("checkpoints/demo_latent_j1.png", dpi=150)
    print("Graphiques sauvegardés dans checkpoints/.")


if __name__ == "__main__":
    main()
