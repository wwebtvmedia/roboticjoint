"""
Pont entre LatentSDESystem (PyTorch) et MuJoCo Python (Google DeepMind).

Permet de piloter un bras robotique multi-joints dans MuJoCo avec :
- Contrôle en impédance PD par joint (+ compensation de gravité optionnelle)
- Injection ou compensation du frottement résiduel appris par Latent SDE
- Rollout complet de trajectoires et génération de données synthétiques
"""

from pathlib import Path
from typing import Dict, Optional, Sequence

import mujoco
import numpy as np
import torch

from multijoints import LatentSDESystem


DEFAULT_JOINT_NAMES = [f"joint_{i}" for i in range(1, 7)]
DEFAULT_ACTUATOR_NAMES = [f"act_{i}" for i in range(1, 7)]


class MuJoCoArmBridge:
    """Wrapper MuJoCo pour bras robotique multi-joints couplé à LatentSDESystem."""

    def __init__(
        self,
        sde_model: LatentSDESystem,
        xml_path: str = "assets/arm_6dof.xml",
        joint_names: Sequence[str] = DEFAULT_JOINT_NAMES,
        actuator_names: Sequence[str] = DEFAULT_ACTUATOR_NAMES,
        device: str = "cpu",
    ):
        xml_file = Path(xml_path)
        if not xml_file.exists():
            raise FileNotFoundError(f"Fichier MJCF introuvable : {xml_file}")

        self.mj_model = mujoco.MjModel.from_xml_path(str(xml_file))
        self.mj_data = mujoco.MjData(self.mj_model)
        self.sde = sde_model.to(device)
        self.device = torch.device(device)

        # Synchroniser le pas de temps physique
        self.mj_model.opt.timestep = float(self.sde.h)

        self.joint_names = list(joint_names)
        self.actuator_names = list(actuator_names)
        self.n_joints = len(self.joint_names)

        if self.n_joints != self.sde.n_joints:
            raise ValueError(
                f"Incohérence n_joints : MJCF ({self.n_joints}) vs LatentSDESystem ({self.sde.n_joints})"
            )

        self.qpos_ids = np.array([self.mj_model.jnt_qposadr[self.mj_model.joint(n).id] for n in self.joint_names])
        self.qvel_ids = np.array([self.mj_model.jnt_dofadr[self.mj_model.joint(n).id] for n in self.joint_names])
        self.act_ids = np.array([self.mj_model.actuator(n).id for n in self.actuator_names])

        self.K_np = self.sde.K.detach().cpu().numpy()
        self.D_np = self.sde.D.detach().cpu().numpy()

    def reset(
        self,
        qpos: Optional[np.ndarray] = None,
        qvel: Optional[np.ndarray] = None,
    ):
        mujoco.mj_resetData(self.mj_model, self.mj_data)
        if qpos is not None:
            self.mj_data.qpos[self.qpos_ids] = np.asarray(qpos, dtype=np.float64)
        if qvel is not None:
            self.mj_data.qvel[self.qvel_ids] = np.asarray(qvel, dtype=np.float64)
        mujoco.mj_forward(self.mj_model, self.mj_data)

    def get_mass_matrix(self) -> np.ndarray:
        """Retourne la matrice d'inertie complète M(q) (n_joints, n_joints)."""
        M = np.zeros((self.mj_model.nv, self.mj_model.nv), dtype=np.float64)
        mujoco.mj_fullM(self.mj_model, self.mj_data, M)
        return M[np.ix_(self.qvel_ids, self.qvel_ids)]

    def get_state(self):
        theta = self.mj_data.qpos[self.qpos_ids].copy()
        omega = self.mj_data.qvel[self.qvel_ids].copy()
        return theta, omega

    @torch.no_grad()
    def step(
        self,
        theta_d: np.ndarray,
        omega_d: np.ndarray,
        z: torch.Tensor,
        friction_mode: str = "simulate",
        use_gravity_comp: bool = True,
        noise: bool = False,
        alpha_d: Optional[np.ndarray] = None,
    ):
        """
        Exécute un pas MuJoCo avec contrôle PD (+ couple calculé optionnel) + friction Latent SDE.

        friction_mode :
          - "simulate"   : applique (tau_cmd - tau_f) pour simuler la friction apprise
          - "compensate" : applique (tau_cmd + tau_f) pour compenser la friction réelle
          - "none"       : contrôle PD pur sans terme SDE
        alpha_d :
          - Accélération désirée q̈_d (n_joints,) pour ajouter M(q) q̈_d (computed torque).
        """
        theta_np, omega_np = self.get_state()
        tau_cmd = self.K_np * (theta_d - theta_np) + self.D_np * (omega_d - omega_np)
        if alpha_d is not None:
            tau_cmd = tau_cmd + self.get_mass_matrix() @ alpha_d

        if friction_mode == "none":
            tau_f_np = np.zeros(self.n_joints, dtype=np.float64)
            z_next = z
        else:
            omega_t = torch.tensor(omega_np, dtype=torch.float32, device=self.device).unsqueeze(0)
            tau_f_t = self.sde.predict_friction(z, omega_t)
            tau_f_np = tau_f_t.squeeze(0).cpu().numpy()

        if friction_mode == "simulate":
            tau_ctrl = tau_cmd - tau_f_np
        elif friction_mode == "compensate":
            tau_ctrl = tau_cmd + tau_f_np
        elif friction_mode == "none":
            tau_ctrl = tau_cmd
        else:
            raise ValueError(f"friction_mode inconnu : {friction_mode}")

        if use_gravity_comp:
            # qfrc_bias contient gravité + forces de Coriolis/centrifuges
            tau_ctrl = tau_ctrl + self.mj_data.qfrc_bias[self.qvel_ids]

        self.mj_data.ctrl[self.act_ids] = tau_ctrl
        mujoco.mj_step(self.mj_model, self.mj_data)

        theta_new, omega_new = self.get_state()

        if friction_mode != "none":
            omega_new_t = torch.tensor(omega_new, dtype=torch.float32, device=self.device).unsqueeze(0)
            z_next = self.sde.latent_step(z, omega_new_t, noise=noise)

        return theta_new, omega_new, z_next, tau_f_np, tau_cmd

    @torch.no_grad()
    def rollout(
        self,
        theta_d: np.ndarray,
        omega_d: np.ndarray,
        qpos_init: Optional[np.ndarray] = None,
        friction_mode: str = "simulate",
        use_gravity_comp: bool = True,
        noise: bool = False,
        alpha_d: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Simule une trajectoire complète (T, n_joints) dans MuJoCo.
        """
        self.sde.eval()
        T = theta_d.shape[0]
        self.reset(qpos=theta_d[0] if qpos_init is None else qpos_init)

        z = torch.zeros(1, self.n_joints, self.sde.z_dim, device=self.device)

        hist = {
            "theta": np.zeros((T, self.n_joints), dtype=np.float32),
            "omega": np.zeros((T, self.n_joints), dtype=np.float32),
            "tau_f": np.zeros((T, self.n_joints), dtype=np.float32),
            "tau_cmd": np.zeros((T, self.n_joints), dtype=np.float32),
            "z": np.zeros((T, self.n_joints, self.sde.z_dim), dtype=np.float32),
        }

        for t in range(T):
            theta_now, omega_now = self.get_state()
            tau_cmd_now = self.K_np * (theta_d[t] - theta_now) + self.D_np * (omega_d[t] - omega_now)
            if friction_mode == "none":
                tau_f_now = np.zeros(self.n_joints, dtype=np.float64)
            elif friction_mode in ("simulate", "compensate"):
                omega_t = torch.tensor(omega_now, dtype=torch.float32, device=self.device).unsqueeze(0)
                tau_f_now = self.sde.predict_friction(z, omega_t).squeeze(0).cpu().numpy()
            else:
                raise ValueError(f"friction_mode inconnu : {friction_mode}")

            hist["theta"][t] = theta_now
            hist["omega"][t] = omega_now
            hist["tau_f"][t] = tau_f_now
            hist["tau_cmd"][t] = tau_cmd_now
            hist["z"][t] = z.squeeze(0).cpu().numpy()

            if t < T - 1:
                _, _, z, _, _ = self.step(
                    theta_d[t],
                    omega_d[t],
                    z,
                    friction_mode=friction_mode,
                    use_gravity_comp=use_gravity_comp,
                    noise=noise,
                    alpha_d=alpha_d[t] if alpha_d is not None else None,
                )

        return hist
