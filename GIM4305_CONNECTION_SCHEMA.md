# Steadywin GIM4305-10 — Connection Schema & Integration Guide

## 1. Hardware Specifications (10:1 Planetary QDD Actuator)
- **Gear Ratio**: 10:1 planetary
- **Supply Voltage**: 24 V DC nominal (12 V – 40 V depending on driver revision: GDZ34 / GDS34)
- **Rated Torque**: ~1.0 – 1.05 N·m (post-reduction)
- **Stall / Peak Torque**: ~3.47 – 3.82 N·m
- **Torque Constant ($K_t$)**:
  - GDZ34 / SDC216 driver: ~0.39 N·m/A
  - GDS34 / SDC01 driver: ~0.62 N·m/A
- **Encoder**: Built-in 14-bit magnetic encoder
- **Bus**: CAN 2.0B at **1 Mbps** (MIT CAN protocol)

---

## 2. Wiring & Connection Schema

```text
  [ 24V DC PSU ]                      [ PC / Raspberry Pi ]
    +24V   GND                          USB-to-CAN Adapter
     |      |                             (CANable / PCAN)
     v      v                                |        |
  +------------------------------------------+--------+---+
  |           XT30(2+2) or JST-GH Hybrid Cable            |
  |   Pin 1: +24V DC                                      |
  |   Pin 2: GND                                          |
  |   Pin 3: CAN_H  <==== Twisted Pair ====> CAN_H        |
  |   Pin 4: CAN_L  <==== Twisted Pair ====> CAN_L        |
  +-------------------------------------------------------+
                     |                |
                  [120 Ω]          [120 Ω]
              (Bus End 1)       (Bus End 2)
```

> **Important**: Always verify the wire colors and pinout printed on your exact driver board (GDZ34 vs. GDS34) before applying 24 V power. Never hot-plug power or CAN lines while powered. Ensure **120 Ω termination resistors** are present at both ends of the CAN bus.

---

## 3. Linux SocketCAN Setup

```bash
# Install python-can
pip install python-can

# Bring up SocketCAN interface at 1 Mbps
sudo ip link set can0 down 2>/dev/null || true
sudo ip link set can0 up type can bitrate 1000000

# Verify interface & frames
ip -details link show can0
candump can0
```

---

## 4. MIT CAN Frame Bit-Packing (1 Mbps, Standard 11-bit ID)

### Special Control Frames (8 bytes)
| Action | Payload (Hex) |
|---|---|
| **Enter Motor Mode** | `FF FF FF FF FF FF FF FC` |
| **Exit Motor Mode** | `FF FF FF FF FF FF FF FD` |
| **Zero Encoder Position** | `FF FF FF FF FF FF FF FE` |

### Command Frame (Host -> Motor, 8 bytes)
| Field | Bits | Range (Default GIM4305-10) |
|---|---|---|
| `p_des` | 16 bits | `[-12.5, +12.5]` rad |
| `v_des` | 12 bits | `[-45.0, +45.0]` rad/s |
| `kp` | 12 bits | `[0.0, 500.0]` N·m/rad |
| `kd` | 12 bits | `[0.0, 5.0]` N·m·s/rad |
| `t_ff` | 12 bits | `[-4.0, +4.0]` N·m (feedforward + SDE friction comp) |

### Feedback Frame (Motor -> Host, 6+ bytes)
- Byte 0: `motor_id` (8 bits)
- Bytes 1–2: `p_act` (16 bits)
- Bytes 3–4 (high nibble): `v_act` (12 bits)
- Bytes 4 (low nibble)–5: `t_act` (12 bits)

---

## 5. Usage with `gim4305_can.py`

```bash
# 1. Dry-run test without physical CAN hardware
python3 gim4305_can.py --mode control --dry-run --duration 1.0

# 2. Record excitation trajectory on real GIM4305-10 (100 Hz)
python3 gim4305_can.py --mode record --channel can0 --motor-id 0x01 --duration 15 --dt 0.01

# 3. Real-time closed-loop control with LatentSDE compensation
python3 gim4305_can.py --mode control --channel can0 --motor-id 0x01 --comp-scale 0.5 --duration 10
```
