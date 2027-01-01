"""
Cinématique directe, jacobienne et cinématique inverse (PyTorch différentiable) :
1. 1-DoF : rotation d'un segment autour d'un axe (X, Y ou Z).
2. 2-DoF : bras planaire à 2 articulations dans le plan XY.
3. 6-DoF : bras complet correspondant exactement à assets/arm_6dof.xml.
"""

from typing import Optional, Tuple, Union

import torch


# ============================================================
# 0. Utilitaires de rotation 3D (SO(3))
# ============================================================

def _rot_x(angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    one = torch.ones_like(c)
    zero = torch.zeros_like(c)
    row0 = torch.stack([one, zero, zero], dim=-1)
    row1 = torch.stack([zero, c, -s], dim=-1)
    row2 = torch.stack([zero, s, c], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def _rot_y(angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    one = torch.ones_like(c)
    zero = torch.zeros_like(c)
    row0 = torch.stack([c, zero, s], dim=-1)
    row1 = torch.stack([zero, one, zero], dim=-1)
    row2 = torch.stack([-s, zero, c], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def _rot_z(angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    one = torch.ones_like(c)
    zero = torch.zeros_like(c)
    row0 = torch.stack([c, -s, zero], dim=-1)
    row1 = torch.stack([s, c, zero], dim=-1)
    row2 = torch.stack([zero, zero, one], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


_ROT_BUILDERS = {"x": _rot_x, "y": _rot_y, "z": _rot_z}


# ============================================================
# 1. Cinématique 1-DoF (1 joint autour d'un axe)
# ============================================================

def forward_kinematics_1dof(
    theta: torch.Tensor,
    link_length: float = 0.4,
    axis: str = "z",
) -> torch.Tensor:
    """
    Cinématique directe d'un joint unique de longueur ``link_length``.

    - axis="z" : bras le long de +X tournant dans le plan XY -> (L cos θ, L sin θ, 0)
    - axis="y" : bras le long de +Z tournant dans le plan XZ -> (L sin θ, 0, L cos θ)
    - axis="x" : bras le long de +Y tournant dans le plan YZ -> (0, L cos θ, L sin θ)

    ``theta`` : (...) -> sortie (..., 3).
    """
    if axis not in _ROT_BUILDERS:
        raise ValueError(f"Axe invalide '{axis}', attendu 'x', 'y' ou 'z'")
    R = _ROT_BUILDERS[axis](theta)
    base_vec = {
        "z": torch.tensor([link_length, 0.0, 0.0], dtype=theta.dtype, device=theta.device),
        "y": torch.tensor([0.0, 0.0, link_length], dtype=theta.dtype, device=theta.device),
        "x": torch.tensor([0.0, link_length, 0.0], dtype=theta.dtype, device=theta.device),
    }[axis]
    return torch.matmul(R, base_vec)


def inverse_kinematics_1dof(
    target_pos: torch.Tensor,
    axis: str = "z",
) -> torch.Tensor:
    """
    Cinématique inverse analytique 1-DoF : retrouve l'angle θ depuis la cible 2D/3D.
    """
    if axis == "z":
        return torch.atan2(target_pos[..., 1], target_pos[..., 0])
    if axis == "y":
        return torch.atan2(target_pos[..., 0], target_pos[..., 2])
    if axis == "x":
        return torch.atan2(target_pos[..., 2], target_pos[..., 1])
    raise ValueError(f"Axe invalide '{axis}', attendu 'x', 'y' ou 'z'")


# ============================================================
# 2. Cinématique 2-DoF (2 joints dans le plan XY)
# ============================================================

def forward_kinematics_2dof(
    theta: torch.Tensor,
    l1: float = 0.4,
    l2: float = 0.35,
    return_elbow: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Cinématique directe d'un bras planaire 2-DoF dans le plan XY.

    ``theta`` : (..., 2) -> ``ee_xy`` : (..., 2).
    Si ``return_elbow=True``, retourne ``(ee_xy, elbow_xy)``.
    """
    if theta.shape[-1] != 2:
        raise ValueError(f"Attendu dernière dimension 2 pour 2-DoF, reçu {theta.shape}")
    t1 = theta[..., 0]
    t12 = t1 + theta[..., 1]

    elbow = torch.stack([l1 * torch.cos(t1), l1 * torch.sin(t1)], dim=-1)
    ee = elbow + torch.stack([l2 * torch.cos(t12), l2 * torch.sin(t12)], dim=-1)
    if return_elbow:
        return ee, elbow
    return ee


def jacobian_2dof(
    theta: torch.Tensor,
    l1: float = 0.4,
    l2: float = 0.35,
) -> torch.Tensor:
    """Jacobienne analytique 2x2 du bras planaire XY : (..., 2) -> (..., 2, 2)."""
    if theta.shape[-1] != 2:
        raise ValueError(f"Attendu dernière dimension 2 pour 2-DoF, reçu {theta.shape}")
    t1 = theta[..., 0]
    t12 = t1 + theta[..., 1]
    s1, c1 = torch.sin(t1), torch.cos(t1)
    s12, c12 = torch.sin(t12), torch.cos(t12)

    row0 = torch.stack([-l1 * s1 - l2 * s12, -l2 * s12], dim=-1)
    row1 = torch.stack([l1 * c1 + l2 * c12, l2 * c12], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def inverse_kinematics_2dof(
    target_xy: torch.Tensor,
    l1: float = 0.4,
    l2: float = 0.35,
    elbow_up: bool = False,
    clamp_workspace: bool = True,
) -> torch.Tensor:
    """
    Cinématique inverse analytique 2-DoF dans le plan XY (loi des cosinus).

    ``target_xy`` : (..., 2) -> ``theta`` : (..., 2).
    """
    x = target_xy[..., 0]
    y = target_xy[..., 1]
    r2 = x * x + y * y
    r = torch.sqrt(r2.clamp_min(1e-12))

    r_min = abs(l1 - l2) + 1e-6
    r_max = (l1 + l2) - 1e-6
    if not clamp_workspace and ((r < abs(l1 - l2) - 1e-6).any() or (r > l1 + l2 + 1e-6).any()):
        raise ValueError("Cible hors de l'espace de travail 2-DoF")

    r_clamped = r.clamp(min=r_min, max=r_max)
    scale = r_clamped / r
    x_c = x * scale
    y_c = y * scale

    cos_t2 = ((r_clamped * r_clamped - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)).clamp(-1.0, 1.0)
    sin_t2 = torch.sqrt((1.0 - cos_t2 * cos_t2).clamp_min(0.0))
    if elbow_up:
        sin_t2 = -sin_t2

    t2 = torch.atan2(sin_t2, cos_t2)
    t1 = torch.atan2(y_c, x_c) - torch.atan2(l2 * sin_t2, l1 + l2 * cos_t2)
    return torch.stack([t1, t2], dim=-1)


# ============================================================
# 3. Cinématique 6-DoF (alignée sur assets/arm_6dof.xml)
# ============================================================

# Offsets et axes exacts de assets/arm_6dof.xml
_ARM6_BASE_OFFSET = (0.0, 0.0, 0.05)
_ARM6_JOINT_OFFSETS = (
    (0.0, 0.0, 0.08),   # joint_1 (Z)
    (0.0, 0.08, 0.04),  # joint_2 (Y)
    (0.0, -0.06, 0.40), # joint_3 (Y)
    (0.0, 0.05, 0.35),  # joint_4 (Y)
    (0.0, 0.0, 0.07),   # joint_5 (Z)
    (0.06, 0.0, 0.03),  # joint_6 (X)
)
_ARM6_JOINT_AXES = ("z", "y", "y", "y", "z", "x")
_ARM6_EE_OFFSET = (0.09, 0.0, 0.0)
_ARM6_LOWER_LIMITS = (-3.1416, -2.356, -2.618, -3.1416, -3.1416, -3.1416)
_ARM6_UPPER_LIMITS = (3.1416, 2.356, 2.618, 3.1416, 3.1416, 3.1416)


def forward_kinematics_arm6dof(
    theta: torch.Tensor,
    return_all: bool = False,
) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Cinématique directe 6-DoF correspondant exactement à ``assets/arm_6dof.xml``.

    ``theta`` : (..., 6)
    Retourne ``(ee_pos, ee_rot)`` de formes ``(..., 3)`` et ``(..., 3, 3)``.
    Si ``return_all=True``, retourne aussi ``joint_positions`` de forme ``(..., 6, 3)``.
    """
    if theta.shape[-1] != 6:
        raise ValueError(f"Attendu 6 joints pour arm6dof, reçu {theta.shape}")

    dtype, device = theta.dtype, theta.device
    batch_shape = theta.shape[:-1]

    pos = torch.tensor(_ARM6_BASE_OFFSET, dtype=dtype, device=device).expand(*batch_shape, 3).clone()
    rot = torch.eye(3, dtype=dtype, device=device).expand(*batch_shape, 3, 3).clone()

    joint_positions = []
    for i, (offset, axis) in enumerate(zip(_ARM6_JOINT_OFFSETS, _ARM6_JOINT_AXES)):
        off_t = torch.tensor(offset, dtype=dtype, device=device)
        pos = pos + torch.matmul(rot, off_t)
        joint_positions.append(pos)
        rot = torch.matmul(rot, _ROT_BUILDERS[axis](theta[..., i]))

    ee_off = torch.tensor(_ARM6_EE_OFFSET, dtype=dtype, device=device)
    ee_pos = pos + torch.matmul(rot, ee_off)

    if return_all:
        return ee_pos, rot, torch.stack(joint_positions, dim=-2)
    return ee_pos, rot


def jacobian_arm6dof(theta: torch.Tensor) -> torch.Tensor:
    """
    Jacobienne géométrique de position 3x6 pour le bras 6-DoF.

    ``theta`` : (..., 6) -> ``J_pos`` : (..., 3, 6).
    """
    if theta.shape[-1] != 6:
        raise ValueError(f"Attendu 6 joints pour arm6dof, reçu {theta.shape}")

    dtype, device = theta.dtype, theta.device
    batch_shape = theta.shape[:-1]

    pos = torch.tensor(_ARM6_BASE_OFFSET, dtype=dtype, device=device).expand(*batch_shape, 3).clone()
    rot = torch.eye(3, dtype=dtype, device=device).expand(*batch_shape, 3, 3).clone()

    axis_vecs = {
        "x": torch.tensor([1.0, 0.0, 0.0], dtype=dtype, device=device),
        "y": torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=device),
        "z": torch.tensor([0.0, 0.0, 1.0], dtype=dtype, device=device),
    }

    p_joints = []
    axes_world = []
    for i, (offset, axis) in enumerate(zip(_ARM6_JOINT_OFFSETS, _ARM6_JOINT_AXES)):
        off_t = torch.tensor(offset, dtype=dtype, device=device)
        pos = pos + torch.matmul(rot, off_t)
        p_joints.append(pos)
        axes_world.append(torch.matmul(rot, axis_vecs[axis]))
        rot = torch.matmul(rot, _ROT_BUILDERS[axis](theta[..., i]))

    ee_pos = pos + torch.matmul(rot, torch.tensor(_ARM6_EE_OFFSET, dtype=dtype, device=device))

    cols = [torch.linalg.cross(axes_world[i], ee_pos - p_joints[i], dim=-1) for i in range(6)]
    return torch.stack(cols, dim=-1)


def inverse_kinematics_arm6dof(
    target_pos: torch.Tensor,
    q_init: Optional[torch.Tensor] = None,
    n_iters: int = 80,
    damping: float = 1e-2,
    tol: float = 1e-5,
) -> torch.Tensor:
    """
    Cinématique inverse 6-DoF en position par moindres carrés amortis (DLS / Levenberg-Marquardt).

    ``target_pos`` : (3,) ou (B, 3) -> ``q`` : (6,) ou (B, 6).
    """
    unbatched = target_pos.ndim == 1
    tgt = target_pos.unsqueeze(0) if unbatched else target_pos
    B = tgt.shape[0]
    dtype, device = tgt.dtype, tgt.device

    if q_init is None:
        q = torch.zeros(B, 6, dtype=dtype, device=device)
        # Légère posture initiale non-singulière
        q[:, 1] = 0.3
        q[:, 2] = 0.6
    else:
        q = q_init.unsqueeze(0).clone() if (unbatched and q_init.ndim == 1) else q_init.clone()

    q_min = torch.tensor(_ARM6_LOWER_LIMITS, dtype=dtype, device=device)
    q_max = torch.tensor(_ARM6_UPPER_LIMITS, dtype=dtype, device=device)
    eye3 = torch.eye(3, dtype=dtype, device=device).unsqueeze(0)

    for _ in range(n_iters):
        ee_pos, _ = forward_kinematics_arm6dof(q)
        err = tgt - ee_pos
        if torch.max(torch.linalg.norm(err, dim=-1)).item() < tol:
            break

        J = jacobian_arm6dof(q)  # (B, 3, 6)
        JJt = torch.bmm(J, J.transpose(-1, -2)) + (damping ** 2) * eye3
        dq = torch.bmm(J.transpose(-1, -2), torch.linalg.solve(JJt, err.unsqueeze(-1))).squeeze(-1)
        q = torch.clamp(q + dq, min=q_min, max=q_max)

    return q.squeeze(0) if unbatched else q
