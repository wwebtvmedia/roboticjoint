"""
Latent SDE – Friction Compensation (Multi-Joints & MuJoCo Ready)
Version complète avec :
- Support multi-joints (N DoF) vectorisé
- Contraintes de positivité sur les paramètres SDE (alpha, beta)
- Séparation de latent_step / predict_friction pour intégration MuJoCo Python
- Config JSON, Load / Save, Visualisations, Métriques track_gap
"""

import json
import os
from typing import Dict, List, Optional, Sequence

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


def load_checkpoint(model, optimizer=None, scheduler=None, path="checkpoints/best_model.pt", device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict"):
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict"):
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    print(f"Checkpoint chargé (epoch {ckpt['epoch']})")
    return ckpt["epoch"], ckpt.get("config")


def _inv_softplus(x: float) -> float:
    x_clamped = max(float(x), 1e-6)
    return float(np.log(np.expm1(x_clamped)))


def _as_joint_tensor(value, n_joints: int) -> torch.Tensor:
    if isinstance(value, (list, tuple)):
        if len(value) != n_joints:
            raise ValueError(f"Attendu {n_joints} valeurs par joint, reçu {len(value)}")
        return torch.tensor(value, dtype=torch.float32)
    return torch.full((n_joints,), float(value), dtype=torch.float32)


# ============================================================
# 1. Réseaux (compatibles batch & multi-joints)
# ============================================================

class DriftNet(nn.Module):
    def __init__(self, z_dim: int = 3, hidden: int = 48, context_dim: int = 0):
        super().__init__()
        self.context_dim = context_dim
        self.net = nn.Sequential(
            nn.Linear(z_dim + 2 + context_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, z_dim),
        )

    def forward(
        self,
        z: torch.Tensor,
        omega: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Transition lisse autour de omega=0 (dérivable et robuste au bruit capteur)
        smooth_sign = torch.tanh(omega / 0.02)
        parts = [z, omega.unsqueeze(-1), smooth_sign.unsqueeze(-1)]
        if self.context_dim > 0:
            if context is None:
                context = torch.zeros(*z.shape[:-1], self.context_dim, dtype=z.dtype, device=z.device)
            parts.append(context)
        x = torch.cat(parts, dim=-1)
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, z_dim: int = 3, hidden: int = 32, context_dim: int = 0):
        super().__init__()
        self.context_dim = context_dim
        self.net = nn.Sequential(
            nn.Linear(z_dim + 1 + context_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        z: torch.Tensor,
        omega: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        parts = [z, omega.unsqueeze(-1)]
        if self.context_dim > 0:
            if context is None:
                context = torch.zeros(*z.shape[:-1], self.context_dim, dtype=z.dtype, device=z.device)
            parts.append(context)
        x = torch.cat(parts, dim=-1)
        return self.net(x).squeeze(-1)


class SlidingWindowEncoder(nn.Module):
    def __init__(self, window: int = 64, z_dim: int = 3, hidden: int = 96):
        super().__init__()
        self.window = window
        self.net = nn.Sequential(
            nn.Linear(window * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, z_dim),
        )

    def forward(self, theta_hist: torch.Tensor, omega_d_hist: torch.Tensor) -> torch.Tensor:
        # Centrage relatif pour rester invariant à l'angle absolu du joint
        theta_rel = theta_hist - theta_hist[..., -1:]
        x = torch.cat([theta_rel, omega_d_hist], dim=-1)
        return self.net(x)


# ============================================================
# 2. Système Latent SDE Multi-Joints
# ============================================================

class LatentSDESystem(nn.Module):
    """
    Modèle Latent SDE multi-joints pour l'estimation et la compensation
    du frottement résiduel sur un bras robotique articulé.

    - Chaque joint j possède son propre état latent z_j ∈ R^{z_dim}.
    - Les paramètres physiques J, K, D, tau_max peuvent être scalaires
      ou définis par joint (listes de longueur n_joints).
    - Peut tourner en mode autonome (dynamique diagonale découplée)
      ou couplé à MuJoCo via `predict_friction()` et `latent_step()`.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        phys = cfg["physical"]
        mod = cfg["model"]

        self.n_joints = int(phys.get("n_joints", 1))
        self.z_dim = int(mod["z_dim"])
        self.window = int(mod["window"])
        self.reencode_every = int(mod.get("reencode_every", 0))
        self.h = float(phys["dt"])

        self.register_buffer("J", _as_joint_tensor(phys["J"], self.n_joints))
        self.register_buffer("K", _as_joint_tensor(phys["K"], self.n_joints))
        self.register_buffer("D", _as_joint_tensor(phys["D"], self.n_joints))
        self.register_buffer("tau_max", _as_joint_tensor(phys["tau_max"], self.n_joints))

        self.encoder = SlidingWindowEncoder(
            window=self.window,
            z_dim=self.z_dim,
            hidden=mod["encoder"]["hidden"],
        )
        context_dim = int(mod["decoder"].get("context_dim", 0))
        self.drift = DriftNet(
            z_dim=self.z_dim,
            hidden=mod["drift"]["hidden"],
            context_dim=int(mod["drift"].get("context_dim", context_dim)),
        )
        self.decoder = Decoder(
            z_dim=self.z_dim,
            hidden=mod["decoder"]["hidden"],
            context_dim=context_dim,
        )

        sde = mod["sde"]
        self.raw_alpha0 = nn.Parameter(torch.tensor(_inv_softplus(sde["alpha0"])))
        self.raw_alpha1 = nn.Parameter(torch.tensor(_inv_softplus(sde["alpha1"])))
        self.raw_beta = nn.Parameter(torch.tensor(_inv_softplus(sde["beta"])))
        self.register_buffer("sigma0", torch.tensor(float(sde["sigma0_init"])))

    @property
    def alpha0(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha0)

    @property
    def alpha1(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha1)

    @property
    def beta(self) -> torch.Tensor:
        return F.softplus(self.raw_beta)

    def alpha(self, omega: torch.Tensor) -> torch.Tensor:
        return self.alpha0 + self.alpha1 * omega.abs()

    def sigma(self, omega: torch.Tensor) -> torch.Tensor:
        return self.sigma0 * torch.exp(-self.beta * omega.abs())

    def predict_friction(
        self,
        z: torch.Tensor,
        omega: torch.Tensor,
        joint_count: Optional[int] = None,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Retourne le couple de frottement borné par joint."""
        tau_max = self.tau_max if joint_count is None else self.tau_max[:joint_count]
        return tau_max * torch.tanh(self.decoder(z, omega, context=context))

    def latent_step(
        self,
        z: torch.Tensor,
        omega_new: torch.Tensor,
        noise: bool = True,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Met à jour l'état latent z selon le schéma semi-implicite d'Euler-Maruyama."""
        a = self.alpha(omega_new).unsqueeze(-1)
        f = self.drift(z, omega_new, context=context)
        z_new = (z + self.h * f) / (1.0 + self.h * a)

        if noise:
            sig = self.sigma(omega_new).unsqueeze(-1)
            scale = sig / torch.sqrt(1.0 + self.h * a) * (self.h ** 0.5)
            z_new = z_new + scale * torch.randn_like(z)

        return z_new

    def encode_window(
        self,
        theta_hist: torch.Tensor,
        omega_d_hist: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode une fenêtre temporelle en état latent par joint.

        theta_hist : (..., W, n_joints) — la dimension temporelle est W et la
        dernière dimension est le joint. La vitesse demandée omega_d est
        optionnelle : si omise, elle est estimée par différences finies
        (avant→dernier échantillon) sur la fenêtre.

        Sortie : (..., n_joints, z_dim).
        """
        if theta_hist.ndim < 2:
            raise ValueError(
                f"encode_window attend (..., W, n_joints), reçu un tenseur de dimension {theta_hist.ndim}"
            )

        w = theta_hist.shape[-2]
        if w < 1:
            raise ValueError("encode_window a besoin d'au moins 1 échantillon temporel")

        if omega_d_hist is None:
            # Vitesse demandée inconnue : approximation par différence finie (rad/s),
            # diffusée sur toute la fenêtre (..., 1, n_joints) -> (..., W, n_joints).
            omega_d_hist = (theta_hist[..., -1, :] - theta_hist[..., 0, :]) / (max(w - 1, 1) * self.h)
            omega_d_hist = omega_d_hist.unsqueeze(-2).expand_as(theta_hist)
        elif omega_d_hist.shape[:-2] != theta_hist.shape[:-2] or omega_d_hist.shape[-2] != w:
            raise ValueError(
                "theta_hist et omega_d_hist doivent partager les dimensions "
                f"(batch..., W, n_joints) : {theta_hist.shape} vs {omega_d_hist.shape}"
            )

        if w < self.window:
            pad = self.window - w
            th = F.pad(theta_hist.transpose(-2, -1), (pad, 0), mode="replicate")
            od = F.pad(omega_d_hist.transpose(-2, -1), (pad, 0), mode="replicate")
        else:
            th = theta_hist[..., -self.window:, :].transpose(-2, -1)
            od = omega_d_hist[..., -self.window:, :].transpose(-2, -1)
        return self.encoder(th, od)

    def physical_step(
        self,
        theta: torch.Tensor,
        omega: torch.Tensor,
        z: torch.Tensor,
        theta_d: torch.Tensor,
        omega_d: torch.Tensor,
        noise: bool = True,
        joint_count: Optional[int] = None,
    ):
        """Pas physique analytique découplé (utile pour entraînement rapide / 1-DoF)."""
        count = self.n_joints if joint_count is None else joint_count
        if count < 1 or count > self.n_joints:
            raise ValueError(f"joint_count must be between 1 and {self.n_joints}")
        J = self.J[:count]
        K = self.K[:count]
        D = self.D[:count]
        tau_cmd = K * (theta_d - theta) + D * (omega_d - omega)
        tau_f = self.predict_friction(z, omega, joint_count=count)

        omega_new = omega + (self.h / J) * (tau_cmd - tau_f)
        theta_new = theta + self.h * omega_new
        z_new = self.latent_step(z, omega_new, noise=noise)

        return theta_new, omega_new, z_new, tau_f, tau_cmd

    def simulate(
        self,
        theta_d,
        omega_d,
        theta_real=None,
        noise=True,
        return_all=False,
        *,
        theta=None,
        omega=None,
    ):
        """Simuler une trajectoire ou un batch de trajectoires.

        ``theta_d`` : (T, N), (B, T, N) ou (B, T) pour un seul joint.
        ``omega_d`` : même forme, vitesses demandées.
        ``theta_real`` : trajectoire mesurée optionnelle pour l'encodeur.

        Retour : ``theta`` (T, N) ou (B, T, N), ou dict complet si
        ``return_all=True``. Les aliases ``theta``/``omega`` sont acceptés.
        """
        theta_d = theta if theta is not None else theta_d
        omega_d = omega if omega is not None else omega_d
        legacy_single = False
        unbatched = False

        if theta_d.ndim == 1:
            theta_d, omega_d = theta_d[None, :, None], omega_d[None, :, None]
            legacy_single, unbatched = True, True
        elif theta_d.ndim == 2:
            if theta_d.shape[1] != self.n_joints:
                # Format historique (B, T) : un échantillon par joint.
                theta_d, omega_d = theta_d[:, :, None], omega_d[:, :, None]
                legacy_single = True
            else:
                # (T, N) : trajectoire multi-joints sans dimension batch.
                theta_d, omega_d = theta_d[None], omega_d[None]
                unbatched = True
        elif theta_d.ndim != 3:
            raise ValueError(
                "theta_d doit être (T,), (T, N), (B, T) ou (B, T, N); "
                f"reçu {theta_d.shape}"
            )

        if omega_d.shape != theta_d.shape:
            raise ValueError(f"omega_d {tuple(omega_d.shape)} != theta_d {tuple(theta_d.shape)}")
        if theta_real is not None:
            if theta_real.ndim == 1:
                theta_real = theta_real[None, :, None]
            elif theta_real.ndim == 2:
                if legacy_single:
                    theta_real = theta_real[:, :, None]
                else:
                    theta_real = theta_real[None]
            if theta_real.shape != theta_d.shape:
                raise ValueError(
                    f"theta_real {tuple(theta_real.shape)} != theta_d {tuple(theta_d.shape)}"
                )

        B, T, N = theta_d.shape
        joint_count = N
        if joint_count > self.n_joints:
            raise ValueError(f"Expected at most {self.n_joints} joints, got {joint_count}")
        device = theta_d.device
        if theta_real is not None:
            # Initialisation causale à t=0 (sans fuite vers le futur)
            z = self.encode_window(theta_real[:, :1], omega_d[:, :1])
            theta = theta_real[:, 0].clone()
            omega = (theta_real[:, 1] - theta_real[:, 0]) / self.h if T >= 2 else torch.zeros(B, N, device=device)
        else:
            z = torch.zeros(B, N, self.z_dim, device=device)
            theta = theta_d[:, 0].clone()
            omega = torch.zeros(B, N, device=device)

        records = []
        for t in range(T):
            if theta_real is not None and t > 0 and self.reencode_every > 0 and t % self.reencode_every == 0:
                start = max(0, t - self.window)
                z = self.encode_window(theta_real[:, start:t], omega_d[:, start:t])

            tau_c = self.K[:joint_count] * (theta_d[:, t] - theta) + self.D[:joint_count] * (omega_d[:, t] - omega)
            tau_f = self.predict_friction(z, omega, joint_count=joint_count)
            records.append((theta, omega, z, tau_f, tau_c))

            if t < T - 1:
                theta, omega, z, _, _ = self.physical_step(
                    theta, omega, z, theta_d[:, t], omega_d[:, t],
                    joint_count=joint_count, noise=noise,
                )

        theta = torch.stack([r[0] for r in records], dim=1)
        omega = torch.stack([r[1] for r in records], dim=1)
        z = torch.stack([r[2] for r in records], dim=1)
        tau_f = torch.stack([r[3] for r in records], dim=1)
        tau_c = torch.stack([r[4] for r in records], dim=1)
        if legacy_single:
            theta, omega, tau_f, tau_c = (x.squeeze(-1) for x in (theta, omega, tau_f, tau_c))
        if unbatched:
            theta, omega, z, tau_f, tau_c = (x[0] for x in (theta, omega, z, tau_f, tau_c))
        if return_all:
            return {"theta": theta, "omega": omega, "z": z, "tau_f": tau_f, "tau_cmd": tau_c}
        return theta



# ============================================================
# 3. Métriques
# ============================================================

def track_gap(theta_sim: torch.Tensor, theta_real: torch.Tensor, reduction: str = "mean"):
    err2 = (theta_sim - theta_real) ** 2
    if reduction == "mean":
        return err2.mean()
    if reduction == "sum":
        return err2.sum()
    return err2


def track_gap_segments(
    theta_sim: torch.Tensor,
    theta_real: torch.Tensor,
    omega_d: torch.Tensor,
    threshold: float = 0.05,
) -> Dict[str, float]:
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

def plot_trajectory_comparison(
    theta_real: np.ndarray,
    theta_sim: np.ndarray,
    omega_d: Optional[np.ndarray] = None,
    joint_idx: int = 0,
    title: str = "Trajectoire",
):
    tr = theta_real[:, joint_idx] if theta_real.ndim == 2 else theta_real
    ts = theta_sim[:, joint_idx] if theta_sim.ndim == 2 else theta_sim
    od = omega_d[:, joint_idx] if (omega_d is not None and omega_d.ndim == 2) else omega_d

    t = np.arange(tr.shape[-1])
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    axes[0].plot(t, tr, label="Réel / Référence", linewidth=2)
    axes[0].plot(t, ts, label="Simulé (Latent SDE)", linestyle="--")
    axes[0].set_ylabel("θ [rad]")
    axes[0].legend()
    axes[0].set_title(f"{title} (joint {joint_idx})")
    axes[0].grid(True, alpha=0.3)

    err = ts - tr
    axes[1].plot(t, err, color="C3")
    axes[1].axhline(0, color="k", linewidth=0.8)
    axes[1].set_ylabel("Erreur [rad]")
    axes[1].set_xlabel("Pas de temps")
    axes[1].grid(True, alpha=0.3)

    if od is not None:
        ax2 = axes[0].twinx()
        ax2.plot(t, od, color="gray", alpha=0.4, label="ωd")
        ax2.set_ylabel("ωd [rad/s]")

    plt.tight_layout()
    return fig


def plot_latent_and_friction(
    z: np.ndarray,
    tau_f: np.ndarray,
    omega: Optional[np.ndarray] = None,
    joint_idx: int = 0,
    title: str = "État latent & frottement",
):
    z_j = z[:, joint_idx, :] if z.ndim == 3 else z
    tf_j = tau_f[:, joint_idx] if tau_f.ndim == 2 else tau_f
    om_j = omega[:, joint_idx] if (omega is not None and omega.ndim == 2) else omega

    t = np.arange(z_j.shape[0])
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    for i in range(z_j.shape[1]):
        axes[0].plot(t, z_j[:, i], label=f"z{i}")
    axes[0].set_ylabel("z")
    axes[0].legend()
    axes[0].set_title(f"{title} (joint {joint_idx})")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, tf_j, color="C1")
    axes[1].set_ylabel("τ_f [Nm]")
    axes[1].grid(True, alpha=0.3)

    if om_j is not None:
        axes[2].plot(t, om_j, color="C2")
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
    metrics: List[Dict[str, float]] = []
    for batch in dataloader:
        theta_real = batch["theta"].to(device)
        theta_d = batch["theta_d"].to(device)
        omega_d = batch["omega_d"].to(device)
        theta_sim = model.simulate(theta_d, omega_d, theta_real=theta_real, noise=False)
        metrics.append(track_gap_segments(theta_sim, theta_real, omega_d))
    if not metrics:
        return {"track_gap_total": 0.0, "track_gap_stop": 0.0, "track_gap_move": 0.0}
    return {k: sum(d[k] for d in metrics) / len(metrics) for k in metrics[0]}


def run_training(model, train_loader, val_loader, config, device="cpu"):
    train_cfg = config["training"]
    ckpt_cfg = config["checkpoint"]

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=train_cfg["n_epochs"],
        eta_min=train_cfg["scheduler"]["eta_min"],
    )

    os.makedirs(ckpt_cfg["save_dir"], exist_ok=True)
    history = {"train_gap": [], "val_gap": []}
    best_val = float("inf")
    sigma0_init = float(config["model"]["sde"]["sigma0_init"])

    for epoch in range(1, train_cfg["n_epochs"] + 1):
        progress = epoch / train_cfg["n_epochs"]
        model.sigma0.fill_(sigma0_init * (1.0 - progress) ** 2)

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
                os.path.join(ckpt_cfg["save_dir"], "best_model.pt"),
            )

        if epoch % ckpt_cfg["save_every"] == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, config,
                os.path.join(ckpt_cfg["save_dir"], f"epoch_{epoch:03d}.pt"),
            )

    plot_training_curves(
        history,
        save_path=os.path.join(ckpt_cfg["save_dir"], "learning_curves.png"),
    )
    print(f"\nMeilleur track_gap validation : {best_val:.6f}")
    return history


if __name__ == "__main__":
    config = load_config("config.json")
    device = config["hardware"]["device"] if torch.cuda.is_available() else "cpu"
    model = LatentSDESystem(config).to(device)
    print(f"Système Latent SDE prêt ({model.n_joints} joints) sur {device}.")
