# RoboticJoint — Latent SDE Friction Modeling, Computed Torque & 6-DoF Kinematics

A PyTorch + MuJoCo framework for **multi-joint residual friction identification and closed-loop compensation** on articulated robotic arms, combining a **physics-guided Latent Stochastic Differential Equation (SDE)** with **differentiable kinematics (1-DoF, 2-DoF, 6-DoF)** and **MuJoCo computed-torque control**.

---

## 1. Algorithm & Mathematical Formulation

### 1.1 Latent SDE Friction Dynamics (`multijoints.py`)
Each joint $j \in \{1, \dots, N\}$ maintains a latent state $z_t \in \mathbb{R}^{d_z}$ capturing unmodeled hysteretic friction, stick-slip, and directional asymmetry:

$$dz_t = \big(-\alpha(\omega_t)\,z_t + f_\theta(z_t, \omega_t, c_t)\big)\,dt + \sigma(\omega_t)\,dW_t$$

- **Velocity-dependent damping**: $\alpha(\omega) = \alpha_0 + \alpha_1 |\omega|$ with $\alpha_0, \alpha_1 > 0$ enforced via `softplus`.
- **Velocity-dependent diffusion**: $\sigma(\omega) = \sigma_0 \exp(-\beta |\omega|)$ with $\beta > 0$ enforced via `softplus`.
- **Smooth drift (`DriftNet`)**: $f_\theta(z, \omega, c)$ takes $[z, \omega, \tanh(\omega / 0.02), c]$ where $c$ is optional physical context (e.g. joint `temperature` and gravity `load`). Using $\tanh(\omega / 0.02)$ instead of a discontinuous `sign` provides smooth gradients and robustness to sensor noise near $\omega = 0$.
- **Semi-implicit Euler–Maruyama integration (`latent_step`)**:
  $$z_{k+1} = \frac{z_k + h\,f_\theta(z_k, \omega_{k+1}, c_{k+1})}{1 + h\,\alpha(\omega_{k+1})} + \frac{\sigma(\omega_{k+1})\sqrt{h}}{\sqrt{1 + h\,\alpha(\omega_{k+1})}}\,\xi_k, \quad \xi_k \sim \mathcal{N}(0, I)$$
- **Bounded friction torque (`Decoder`)**:
  $$\tau_f(z, \omega, c) = \tau_{\max} \odot \tanh\!\big(g_\phi(z, \omega, c)\big) \in [-\tau_{\max}, \tau_{\max}]$$
- **Shift-invariant window encoder (`SlidingWindowEncoder`)**: encodes $(\theta_{\text{hist}} - \theta_{\text{hist}}[-1], \omega_{\text{hist}})$ over a 64-step history window to initialize $z_0$ (supporting causal warm-start on real trajectories).

### 1.2 Analytical Symplectic Mechanics (`physical_step`)
For fast decoupled training on joint-space trajectories:
$$\tau_{\text{cmd}} = K(\theta_d - \theta_k) + D(\omega_d - \omega_k)$$
$$\omega_{k+1} = \omega_k + \frac{h}{J}(\tau_{\text{cmd}} - \tau_f), \quad \theta_{k+1} = \theta_k + h\,\omega_{k+1}$$

### 1.3 MuJoCo 6-DoF Computed Torque & Compensation (`mujoco_bridge.py`)
When coupled to the full rigid-body arm (`assets/arm_6dof.xml`) in MuJoCo, `MuJoCoArmBridge` computes the exact inverse-dynamics **computed torque** using MuJoCo's mass matrix `mj_fullM` and bias forces `qfrc_bias`:

$$\tau_{\text{ctrl}} = \underbrace{M(q)\ddot{q}_d + C(q,\dot{q})\dot{q} + g(q)}_{\text{Computed Torque (MuJoCo)}} + \underbrace{K(\theta_d - \theta) + D(\omega_d - \omega)}_{\text{PD Feedback}} \pm \underbrace{\tau_f(z, \omega, c)}_{\text{Latent SDE}}$$

- `friction_mode="compensate"`: adds $+\tau_f$ to cancel real joint friction.
- `friction_mode="simulate"`: subtracts $-\tau_f$ to inject learned friction into simulation.
- `alpha_d`: optional desired acceleration $\ddot{q}_d$ enabling the $M(q)\ddot{q}_d$ inertial feedforward term.

### 1.4 Differentiable Kinematics (`kinematics.py`)
- **1-DoF**: `forward_kinematics_1dof`, `inverse_kinematics_1dof` (rotation around `x`, `y`, or `z`).
- **2-DoF (XY plane)**: `forward_kinematics_2dof`, `jacobian_2dof`, analytical `inverse_kinematics_2dof`.
- **6-DoF Arm**: `forward_kinematics_arm6dof`, geometric `jacobian_arm6dof`, and damped least-squares `inverse_kinematics_arm6dof` aligned with `assets/arm_6dof.xml` (verified against MuJoCo `ee_site` to $< 10^{-6}\text{ m}$).

---

## 2. Verified Benchmarks & Baseline Ablations (`benchmark_ablation.py`)

### Head-to-Head Ablation on TL-GMS J2 (Identical Splits)
| Model | `J2_validation.csv` (RMSE / MAE / R² / NRMSE) | `J2_robot_trial.csv` 54.9k raw pts (RMSE / MAE / R² / NRMSE) |
| :--- | :---: | :---: |
| **Coulomb + Viscous** | `1.0549 N·m` / `0.7558` / `0.8711` / `9.51%` | `1.4790 N·m` / `0.9891` / `0.8322` / `14.35%` |
| **LuGre + Temp/Load** | `1.4002 N·m` / `1.0789` / `0.7730` / `12.62%` | `2.0726 N·m` / `1.8274` / `0.6705` / `20.11%` |
| **Stribeck + Temp/Load** | `0.9005 N·m` / `0.6706` / `0.9061` / `8.12%` | `1.1644 N·m` / `0.7669` / `0.8960` / `11.30%` |
| **Stateless MLP (no $z_t$)** | `1.0847 N·m` / `0.8760` / `0.8637` / `9.78%` | `2.0018 N·m` / `1.6359` / `0.6927` / `19.42%` |
| **GRU (32-hidden, warm-start)** | `0.9145 N·m` / `0.5070` / `0.9032` / `8.24%` | `1.6088 N·m` / `0.9252` / `0.8015` / `15.61%` |
| **LatentSDE (Ours)** | **`0.5847 N·m` / `0.3554` / `0.9604` / `5.27%`** | **`0.9765 N·m` / `0.5918` / `0.9269` / `9.47%`** |

### Regime Breakdown (`J2_validation.csv`), Blind J3 & Latency
- **Zero-crossing (`|v| < 0.1 rad/s`)**: LatentSDE `RMSE = 0.7513 N·m (R² = 0.9262)` vs. Stribeck `1.1144 N·m (R² = 0.8375)` (**−32.6% RMSE**).
- **High-speed (`|v| >= 0.1 rad/s`)**: LatentSDE `RMSE = 0.3357 N·m (R² = 0.9883)` vs. Stribeck `0.6060 N·m (R² = 0.9619)`.
- **Cold / Warm / High-Load**: `R² = 0.9534` (cold), `0.9621` (warm), `0.9549` (high load).
- **True Blind J3 Held-Out Split** (trained on first 70% of `J3_train.csv` runs, tested on unseen last 30% = 42 segments): **`RMSE = 0.3883 N·m`**, **`MAE = 0.2975 N·m`**, **`R² = 0.9684`**, **`NRMSE = 5.95%`**. (`J3_development.csv`: `RMSE = 0.2312 N·m`, `R² = 0.9844`.)
- **Inference Latency (PyTorch CPU, `batch=1`)**: **`403.9 µs/step`** (~2.47 kHz).

### Closed-Loop 6-DoF MuJoCo Stribeck Friction Compensation (`closed_loop_eval.py`)
- **Friction-induced tracking error vs. ideal**: reduced by **29.8%** (`0.0172` → `0.0121 rad` RMSE) after 40 epochs on a single 1.2 s excitation trajectory (*sim-to-sim*; physical HIL validation on GIM4305-10 via `gim4305_can.py` is the next hardware step).

---

## 3. Repository Structure & Usage

```bash
# Run full test suite (27 tests: SDE, axis ID, kinematics, real-data loaders, ablations, closed-loop, GIM4305, IHM16M1)
pytest -v

# Run MuJoCo 6-DoF demo
python3 demo_mujoco.py

# Run closed-loop computed-torque + Stribeck compensation benchmark
python3 closed_loop_eval.py

# Train & evaluate on TL-GMS real robot dataset (place TL-GMS_dataset.zip in data/)
python3 train_real_data.py --dataset tlgms-torque --joint q2 --path data/TL-GMS_dataset.zip --epochs 15
python3 train_real_data.py --dataset tlgms-torque --joint q3 --path data/TL-GMS_dataset.zip --epochs 15
```

- [multijoints.py](multijoints.py) — Core `LatentSDESystem`, encoder, drift, decoder, training/validation utilities
- [identify_axis.py](identify_axis.py) — Full axis identification (`delay`, `J_eff`, `K_t`, 6 Stribeck/Hersey params, auto-tuned `K/D`) & compact SDE config (<5k params)
- [gim4305_can.py](gim4305_can.py) & [GIM4305_CONNECTION_SCHEMA.md](GIM4305_CONNECTION_SCHEMA.md) — Steadywin GIM4305-10 MIT CAN driver & wiring
- [ihm16m1_bench.py](ihm16m1_bench.py) & [IHM16M1_BENCH_GUIDE.md](IHM16M1_BENCH_GUIDE.md) — STM32 Nucleo + X-NUCLEO-IHM16M1 (STSPIN830) Gimbal BLDC test bench
- [mujoco_bridge.py](mujoco_bridge.py) — `MuJoCoArmBridge` with computed torque (`M(q)q̈_d + qfrc_bias`) & SDE friction
- [kinematics.py](kinematics.py) — Differentiable 1-DoF, 2-DoF (XY), and 6-DoF FK / Jacobian / IK
- [train_real_data.py](train_real_data.py) — Loaders & trainers for TL-GMS (J2/J3) and NASA Robonaut
- [closed_loop_eval.py](closed_loop_eval.py) — Closed-loop MuJoCo Stribeck compensation benchmark
- [docs/index.html](docs/index.html) — Project overview web page
