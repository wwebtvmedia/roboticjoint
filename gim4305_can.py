"""
Driver SocketCAN (protocole MIT CAN) & boucle d'acquisition / compensation
LatentSDESystem pour actionneur Steadywin GIM4305-10 (réduction 10:1).

Modes :
  1. --mode record  : excitation dynamique (balayage lent + multi-sinus) et export CSV
  2. --mode control : compensation temps réel du frottement via LatentSDESystem
  3. --dry-run      : test hors ligne sans adaptateur CAN physique

Prérequis Linux :
  pip install python-can
  sudo ip link set can0 up type can bitrate 1000000
"""

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from multijoints import LatentSDESystem, load_config


# Commandes spéciales MIT CAN (8 octets)
CMD_ENTER_MOTOR = bytes([0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFC])
CMD_EXIT_MOTOR = bytes([0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFD])
CMD_ZERO_POS = bytes([0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFE])


@dataclass
class GIM4305Limits:
    """Bornes d'encodage MIT CAN pour Steadywin GIM4305-10."""
    p_min: float = -12.5
    p_max: float = 12.5
    v_min: float = -45.0
    v_max: float = 45.0
    kp_min: float = 0.0
    kp_max: float = 500.0
    kd_min: float = 0.0
    kd_max: float = 5.0
    t_min: float = -4.0
    t_max: float = 4.0


def float_to_uint(x: float, x_min: float, x_max: float, bits: int) -> int:
    span = x_max - x_min
    clamped = min(max(float(x), x_min), x_max)
    return int((clamped - x_min) * ((1 << bits) - 1) / span)


def uint_to_float(x_int: int, x_min: float, x_max: float, bits: int) -> float:
    span = x_max - x_min
    return float(x_int) * span / float((1 << bits) - 1) + x_min


def pack_mit_command(
    p_des: float,
    v_des: float,
    kp: float,
    kd: float,
    t_ff: float,
    limits: GIM4305Limits = GIM4305Limits(),
) -> bytes:
    """Encode (p_des, v_des, kp, kd, t_ff) en trame MIT CAN 8 octets."""
    p_int = float_to_uint(p_des, limits.p_min, limits.p_max, 16)
    v_int = float_to_uint(v_des, limits.v_min, limits.v_max, 12)
    kp_int = float_to_uint(kp, limits.kp_min, limits.kp_max, 12)
    kd_int = float_to_uint(kd, limits.kd_min, limits.kd_max, 12)
    t_int = float_to_uint(t_ff, limits.t_min, limits.t_max, 12)

    return bytes([
        (p_int >> 8) & 0xFF,
        p_int & 0xFF,
        (v_int >> 4) & 0xFF,
        ((v_int & 0x0F) << 4) | ((kp_int >> 8) & 0x0F),
        kp_int & 0xFF,
        (kd_int >> 4) & 0xFF,
        ((kd_int & 0x0F) << 4) | ((t_int >> 8) & 0x0F),
        t_int & 0xFF,
    ])


def unpack_mit_feedback(
    data: bytes,
    limits: GIM4305Limits = GIM4305Limits(),
) -> Tuple[int, float, float, float]:
    """Décode la trame retour (6+ octets) -> (motor_id, pos_rad, vel_rad_s, torque_nm)."""
    if len(data) < 6:
        raise ValueError(f"Trame retour trop courte ({len(data)} octets, attendu >= 6)")
    motor_id = data[0]
    p_int = (data[1] << 8) | data[2]
    v_int = (data[3] << 4) | (data[4] >> 4)
    t_int = ((data[4] & 0x0F) << 8) | data[5]

    pos = uint_to_float(p_int, limits.p_min, limits.p_max, 16)
    vel = uint_to_float(v_int, limits.v_min, limits.v_max, 12)
    tau = uint_to_float(t_int, limits.t_min, limits.t_max, 12)
    return motor_id, pos, vel, tau


class GIM4305Controller:
    """Interface SocketCAN (ou dry-run simulé) pour Steadywin GIM4305-10."""

    def __init__(
        self,
        channel: str = "can0",
        motor_id: int = 0x01,
        limits: Optional[GIM4305Limits] = None,
        dry_run: bool = False,
    ):
        self.channel = channel
        self.motor_id = motor_id
        self.limits = limits or GIM4305Limits()
        self.dry_run = dry_run
        self._sim_pos = 0.0
        self._sim_vel = 0.0
        self._bus = None

        if not dry_run:
            import can  # python-can
            self._can = can
            self._bus = can.interface.Bus(channel=channel, bustype="socketcan")

    def _send(self, payload: bytes) -> Tuple[int, float, float, float]:
        if self.dry_run:
            # Simule une réponse 1er ordre si aucun bus CAN physique
            if payload not in (CMD_ENTER_MOTOR, CMD_EXIT_MOTOR, CMD_ZERO_POS):
                p_int = (payload[0] << 8) | payload[1]
                p_des = uint_to_float(p_int, self.limits.p_min, self.limits.p_max, 16)
                vel = (p_des - self._sim_pos) * 10.0
                self._sim_pos += vel * 0.01
                self._sim_vel = vel
            return self.motor_id, self._sim_pos, self._sim_vel, 0.0

        msg = self._can.Message(arbitration_id=self.motor_id, data=payload, is_extended_id=False)
        self._bus.send(msg)
        rx = self._bus.recv(timeout=0.02)
        if rx is None:
            raise TimeoutError(f"Aucune réponse CAN du GIM4305-10 (ID=0x{self.motor_id:02X})")
        return unpack_mit_feedback(bytes(rx.data), self.limits)

    def enable(self):
        return self._send(CMD_ENTER_MOTOR)

    def disable(self):
        return self._send(CMD_EXIT_MOTOR)

    def zero_position(self):
        return self._send(CMD_ZERO_POS)

    def command(self, p_des: float, v_des: float, kp: float, kd: float, t_ff: float):
        frame = pack_mit_command(p_des, v_des, kp, kd, t_ff, self.limits)
        return self._send(frame)

    def close(self):
        if self._bus is not None:
            self._bus.shutdown()
            self._bus = None


def record_excitation(
    ctrl: GIM4305Controller,
    out_csv: str,
    duration_s: float = 10.0,
    dt: float = 0.01,
    kp: float = 15.0,
    kd: float = 0.5,
):
    """Exécute un signal d'excitation multi-sinus et enregistre le CSV pour train_real_data.py."""
    steps = int(duration_s / dt)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    ctrl.enable()
    try:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "dt", "q2", "velocity", "tau_meas", "valid", "reset"])
            t0 = time.perf_counter()
            for i in range(steps):
                t = i * dt
                p_des = 0.6 * np.sin(2.0 * np.pi * 0.4 * t) + 0.3 * np.sin(2.0 * np.pi * 1.1 * t)
                v_des = 0.6 * 2.0 * np.pi * 0.4 * np.cos(2.0 * np.pi * 0.4 * t) + 0.3 * 2.0 * np.pi * 1.1 * np.cos(2.0 * np.pi * 1.1 * t)
                _, pos, vel, tau = ctrl.command(p_des, v_des, kp=kp, kd=kd, t_ff=0.0)
                writer.writerow([f"{t:.6f}", f"{dt:.6f}", f"{pos:.6f}", f"{vel:.6f}", f"{tau:.6f}", 1, 1 if i == 0 else 0])

                elapsed = time.perf_counter() - t0
                sleep_s = (i + 1) * dt - elapsed
                if sleep_s > 0:
                    time.sleep(sleep_s)
    finally:
        ctrl.disable()
        ctrl.close()


@torch.no_grad()
def run_closed_loop_compensation(
    ctrl: GIM4305Controller,
    ckpt_path: Optional[str] = None,
    duration_s: float = 5.0,
    dt: float = 0.01,
    kp: float = 20.0,
    kd: float = 0.8,
    comp_scale: float = 0.5,
    tau_limit: float = 3.0,
):
    """Boucle fermée temps réel : PD + compensation de frottement LatentSDESystem."""
    if ckpt_path and Path(ckpt_path).exists():
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model = LatentSDESystem(ckpt["config"])
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        cfg = load_config("config.json")
        cfg["physical"]["n_joints"] = 1
        cfg["physical"]["J"] = [0.02]
        cfg["physical"]["K"] = [kp]
        cfg["physical"]["D"] = [kd]
        cfg["physical"]["tau_max"] = [tau_limit]
        model = LatentSDESystem(cfg)
    model.eval()

    steps = int(duration_s / dt)
    ctrl.enable()
    try:
        _, pos0, vel0, _ = ctrl.command(0.0, 0.0, kp=0.0, kd=0.0, t_ff=0.0)
        th_0 = torch.tensor([[[pos0]]], dtype=torch.float32)
        om_0 = torch.tensor([[[vel0]]], dtype=torch.float32)
        z = model.encode_window(th_0, om_0)

        t0 = time.perf_counter()
        for i in range(steps):
            t = i * dt
            p_des = 0.5 * np.sin(2.0 * np.pi * 0.5 * t)
            v_des = 0.5 * 2.0 * np.pi * 0.5 * np.cos(2.0 * np.pi * 0.5 * t)

            om_t = torch.tensor([[vel0]], dtype=torch.float32)
            tau_f = float(model.predict_friction(z, om_t, joint_count=1).item()) * comp_scale
            t_ff = float(np.clip(tau_f, -tau_limit, tau_limit))

            _, pos0, vel0, _ = ctrl.command(p_des, v_des, kp=kp, kd=kd, t_ff=t_ff)
            om_new = torch.tensor([[vel0]], dtype=torch.float32)
            z = model.latent_step(z, om_new, noise=False)

            elapsed = time.perf_counter() - t0
            sleep_s = (i + 1) * dt - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        ctrl.disable()
        ctrl.close()


def main():
    parser = argparse.ArgumentParser(description="Steadywin GIM4305-10 CAN Driver + LatentSDE")
    parser.add_argument("--mode", choices=("record", "control"), default="control")
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--motor-id", type=lambda x: int(x, 0), default=0x01)
    parser.add_argument("--out-csv", default="data/gim4305_excitation.csv")
    parser.add_argument("--ckpt", default="checkpoints/best_tlgms_torque.pt")
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--comp-scale", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    ctrl = GIM4305Controller(channel=args.channel, motor_id=args.motor_id, dry_run=args.dry_run)
    if args.mode == "record":
        record_excitation(ctrl, args.out_csv, duration_s=args.duration, dt=args.dt)
        print(f"Acquisition enregistrée dans {args.out_csv}")
    else:
        run_closed_loop_compensation(
            ctrl,
            ckpt_path=args.ckpt,
            duration_s=args.duration,
            dt=args.dt,
            comp_scale=args.comp_scale,
        )
        print("Boucle fermée GIM4305-10 terminée proprement.")


if __name__ == "__main__":
    main()
