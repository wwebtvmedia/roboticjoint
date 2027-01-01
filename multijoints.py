"""
Latent SDE – Friction Compensation (Banc en prise directe)
Version complète avec :
- Config JSON
- Load / Save
- Visualisations
- Simulateur physique semi-implicite
- Métriques track_gap
- Structure extensible vers multi-joints / RL / sim-to-real
"""

import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

# ============================================================
# 0. Utilitaires Config & Checkpoint
# ============================================================

def load_config(path: str = "config.json") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_config(config: dict, path: str = "config.json"):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"Config sauvegardée → {path}")

def save_checkpoint(model, optimizer, scheduler, epoch, config, path):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "config": config,
    }, path)
    print(f"Checkpoint → {path}")

def load_checkpoint(model, optimizer, scheduler, path, device="cuda"):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler and ckpt.get("scheduler_state_dict"):
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    print(f"Checkpoint chargé (epoch {ckpt['epoch']})")
    return ckpt["epoch"], ckpt.get("config")

# ============================================================
# 1. Réseaux
# ============================================================

class DriftNet(nn.Module):
    def __init__(self, z_dim=3, hidden=48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim + 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, z_dim)
        )

    def forward(self, z, omega):
        sign = torch.sign(omega + 1e-8)
        x = torch.cat([z, omega.unsqueeze(-1), sign.unsqueeze(-1)], dim=-1)
        return self.net(x)

class Decoder(nn.Module):
    def __init__(self, z_dim=3, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, z, omega):
        x = torch.cat([z, omega.unsqueeze(-1)], dim=-1)
        return self.net(x).squeeze(-1)

class SlidingWindowEncoder(nn.Module):
    def __init__(self, window=64, z_dim=3, hidden=96):
        super().__init__()
        self.window = window
        self.net = nn.Sequential(
            nn.Linear(window * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, z_dim)
        )

    def forward(self, theta_hist, omega_d_hist):
        x = torch.cat([theta_hist, omega_d_hist], dim=-1)
        return self.net(x)

# ============================================================
# 2. Système Latent SDE + Simulateur physique
# ============================================================

class LatentSDESystem(nn.Module):
    """
    Correspondance avec les bonnes pratiques simulateur :

    1. Paramétrage du joint (ici 1 axe revolute en prise directe)
       - Type : revolute
       - Axe : Z (à vérifier dans ton URDF / MuJoCo / Isaac)
       - Limites : gérées par tau_max + saturation
       - Dynamique : J, frottement latente (au lieu de sec+visqueux classique),
         amortissement D et raideur K d'impédance

    2. Mode de contrôle
       - Ici : Impédance (PD) → couple τ_cmd = K(θd-θ) + D(ωd-ω)
       - Le réseau n'apprend que le frottement résiduel τ_f
       - Très stable pour sim-to-real

    3. Sim-to-real
       - Domain randomization possible sur J, K, D, tau_max, alpha, sigma
       - Observation : θ, ω, (optionnel τ_f)
    """

    def __init__(self, cfg: dict):
        super().__init__()
        phys = cfg["physical"]
        mod = cfg["model"]

        self.z_dim = mod["z_dim"]
        self.window = mod["window"]
        self.reencode_every = mod.get("reencode_every", 0)

        self.J = phys["J"]
        self.K = phys["K"]
        self.D = phys["D"]
        self.tau_max = phys["tau_max"]
        self.h = phys["dt"]

        self.encoder = SlidingWindowEncoder(
            window=self.window,
            z_dim=self.z_dim,
            hidden=mod["encoder"]["hidden"]
        )
        self.drift = DriftNet(z_dim=self.z_dim, hidden=mod["drift"]["hidden"])
        self.decoder = Decoder(z_dim=self.z_dim, hidden=mod["decoder"]["hidden"])

        sde = mod["sde"]
        self.alpha0 = nn.Parameter(torch.tensor(float(sde["alpha0"])))
        self.alpha1 = nn.Parameter(torch.tensor(float(sde["alpha1"])))
        self.sigma0 = nn.Parameter(torch.tensor(float(sde["sigma0_init"])))
        self.beta = nn.Parameter(torch.tensor(float(sde["beta"])))

    def alpha(self, omega):
        return self.alpha0 + self.alpha1 * omega.abs()

    def sigma(self, omega):
        return self.sigma0 * torch.exp(-self.beta * omega.abs())

    def physical_step(self, theta, omega, z, theta_d, omega_d, noise=True):
        # --- Mode de contrôle : Impédance (PD) ---
        tau_cmd = self.K * (theta_d - theta) + self.D * (omega_d - omega)

        # --- Frottement latente borné (sécurité) ---
        tau_f = self.tau_max * torch.tanh(self.decoder(z, omega))

        # --- Dynamique du joint (1 DoF revolute) ---
        omega_new = omega + (self.h / self.J) * (tau_cmd - tau_f)
        theta_new = theta + self.h * omega_new

        # --- Latent SDE ---
        a = self.alpha(omega_new)
        f = self.drift(z, omega_new)
        z_new = (z + self.h * f) / (1.0 + self.h * a)

        if noise:
            sig = self.sigma(omega_new)
            scale = sig / torch.sqrt(1.0 + self.h * a) * (self.h ** 0.5)
            z_new = z_new + scale * torch.randn_like(z)

        return theta_new, omega_new, z_new, tau_f, tau_cmd

    def simulate(self, theta_d, omega_d, theta_real=None, noise=True, return_all=False):
        B, T = theta_d.shape
        device = theta_d.device

        # Initialisation z via encodeur
        if theta_real is not None:
            w = min(self.window, T)
            th = theta_real[:, :w]
            od = omega_d[:, :w]
            if w < self.window:
                pad = self.window - w
                th = F.pad(th, (pad, 0), mode="replicate")
                od = F.pad(od, (pad, 0), mode="replicate")
            z = self.encoder(th, od)
        else:
            z = torch.zeros(B, self.z_dim, device=device)

        theta = theta_d[:, 0].clone()
        omega = torch.zeros(B, device=device)

        hist = {k: [] for k in ["theta", "omega", "z", "tau_f", "tau_cmd"]}

        for t in range(T):
            if (self.reencode_every > 0 and t > 0 and t % self.reencode_every == 0
                    and theta_real is not None):
                start = max(0, t - self.window)
                th = theta_real[:, start:t]
                od = omega_d[:, start:t]
                if th.shape[1] < self.window:
                    pad = self.window - th.shape[1]
                    th = F.pad(th, (pad, 0), mode="replicate")
                    od = F.pad(od, (pad, 0), mode="replicate")
                z = self.encoder(th, od)

            theta, omega, z, tau_f, tau_cmd = self.physical_step(
                theta, omega, z, theta_d[:, t], omega_d[:, t], noise=noise
            )
            hist["theta"].append(theta)
            hist["omega"].append(omega)
            hist["z"].append(z)
            hist["tau_f"].append(tau_f)
            hist["tau_cmd"].append(tau_cmd)

        for k in hist:
            hist[k] = torch.stack(hist[k], dim=1)

        if return_all:
            return hist
        return hist["theta"]

# ============================================================
# 3. Métriques
# ============================================================

def track_gap(theta_sim, theta_real, reduction="mean"):
    err2 = (theta_sim - theta_real) ** 2
    if reduction == "mean":
        return err2.mean()
    if reduction == "sum":
        return err2.sum()
    return err2

def track_gap_segments(theta_sim, theta_real, omega_d, threshold=0.05):
    speed = omega_d.abs()
    mask_stop = speed < threshold
    mask_move = ~mask_stop

    total = track_gap(theta_sim, theta_real).item()
    stop = ((theta_sim - theta_real)[mask_stop] ** 2).mean().item() if mask_stop.any() else 0.0
    move = ((theta_sim - theta_real)[mask_move] ** 2).mean().item() if mask_move.any() else 0.0
    return {"track_gap_total": total, "track_gap_stop": stop, "track_gap_move": move}

# ============================================================
# 4. Visualisations
# ============================================================

def plot_trajectory_comparison(theta_real, theta_sim, omega_d=None, title="Trajectoire"):
    t = np.arange(theta_real.shape[-1])
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    axes[0].plot(t, theta_real, label="Réel", linewidth=2)
    axes[0].plot(t, theta_sim, label="Simulé (Latent SDE)", linestyle="--")
    axes[0].set_ylabel("θ [rad]")
    axes[0].legend()
    axes[0].set_title(title)
    axes[0].grid(True, alpha=0.3)

    err = theta_sim - theta_real
    axes[1].plot(t, err, color="C3")
    axes[1].axhline(0, color="k", linewidth=0.8)
    axes[1].set_ylabel("Erreur [rad]")
    axes[1].set_xlabel("Pas de temps")
    axes[1].grid(True, alpha=0.3)

    if omega_d is not None:
        ax2 = axes[0].twinx()
        ax2.plot(t, omega_d, color="gray", alpha=0.4, label="ωd")
        ax2.set_ylabel("ωd [rad/s]")

    plt.tight_layout()
    return fig

def plot_latent_and_friction(z, tau_f, omega=None, title="État latent & frottement"):
    t = np.arange(z.shape[0])
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    for i in range(z.shape[1]):
        axes[0].plot(t, z[:, i], label=f"z{i}")
    axes[0].set_ylabel("z")
    axes[0].legend()
    axes[0].set_title(title)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, tau_f, color="C1")
    axes[1].set_ylabel("τ_f [Nm]")
    axes[1].grid(True, alpha=0.3)

    if omega is not None:
        axes[2].plot(t, omega, color="C2")
        axes[2].set_ylabel("ω [rad/s]")
        axes[2].set_xlabel("Pas de temps")
        axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig

def plot_training_curves(history: dict, save_path: Optional[str] = None):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(history["train_gap"], label="Train track_gap")
    ax.plot(history["val_gap"], label="Val track_gap")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("track_gap")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title("Courbes d'apprentissage")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig

# ============================================================
# 5. Entraînement / Validation
# ============================================================

def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total = 0.0
    n = 0
    for batch in dataloader:
        theta_real = batch["theta"].to(device)
        theta_d = batch["theta_d"].to(device)
        omega_d = batch["omega_d"].to(device)

        optimizer.zero_grad()
        theta_sim = model.simulate(theta_d, omega_d, theta_real=theta_real, noise=True)
        loss = track_gap(theta_sim, theta_real)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item()
        n += 1
    return total / max(n, 1)

@torch.no_grad()
def validate(model, dataloader, device):
    model.eval()
    metrics = []
    for batch in dataloader:
        theta_real = batch["theta"].to(device)
        theta_d = batch["theta_d"].to(device)
        omega_d = batch["omega_d"].to(device)
        theta_sim = model.simulate(theta_d, omega_d, theta_real=theta_real, noise=False)
        metrics.append(track_gap_segments(theta_sim, theta_real, omega_d))
    avg = {k: sum(d[k] for d in metrics) / len(metrics) for k in metrics[0]}
    return avg

def run_training(model, train_loader, val_loader, config, device="cuda"):
    train_cfg = config["training"]
    ckpt_cfg = config["checkpoint"]

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"]
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=train_cfg["n_epochs"],
        eta_min=train_cfg["scheduler"]["eta_min"]
    )

    os.makedirs(ckpt_cfg["save_dir"], exist_ok=True)
    history = {"train_gap": [], "val_gap": []}
    best_val = float("inf")

    for epoch in range(1, train_cfg["n_epochs"] + 1):
        # Annealing sigma
        progress = epoch / train_cfg["n_epochs"]
        with torch.no_grad():
            model.sigma0.copy_(
                torch.tensor(0.08 * (1.0 - progress) ** 2, device=device)
            )

        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_metrics = validate(model, val_loader, device)
        scheduler.step()

        history["train_gap"].append(train_loss)
        history["val_gap"].append(val_metrics["track_gap_total"])

        print(
            f"Epoch {epoch:3d} | Train: {train_loss:.6f} | "
            f"Val: {val_metrics['track_gap_total']:.6f} "
            f"(stop={val_metrics['track_gap_stop']:.6f}, "
            f"move={val_metrics['track_gap_move']:.6f}) | "
            f"σ0={model.sigma0.item():.4f}"
        )

        if val_metrics["track_gap_total"] < best_val:
            best_val = val_metrics["track_gap_total"]
            save_checkpoint(
                model, optimizer, scheduler, epoch, config,
                os.path.join(ckpt_cfg["save_dir"], "best_model.pt")
            )

        if epoch % ckpt_cfg["save_every"] == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, config,
                os.path.join(ckpt_cfg["save_dir"], f"epoch_{epoch:03d}.pt")
            )

    plot_training_curves(history, save_path=os.path.join(ckpt_cfg["save_dir"], "learning_curves.png"))
    print(f"\nMeilleur track_gap validation : {best_val:.6f}")
    return history

# ============================================================
# 6. Point d'entrée
# ============================================================

if __name__ == "__main__":
    config = load_config("config.json")          # charge ton JSON
    device = config["hardware"]["device"] if torch.cuda.is_available() else "cpu"

    model = LatentSDESystem(config).to(device)

    # Exemple : charger un checkpoint existant
    # start_epoch, _ = load_checkpoint(model, optimizer, scheduler, "checkpoints/best_model.pt", device)

    # train_loader = ...
    # val_loader = ...
    # history = run_training(model, train_loader, val_loader, config, device=device)
    print("Système prêt. Branche tes DataLoader et lance run_training().")
