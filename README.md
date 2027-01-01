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

## 2. Verified Benchmarks

### Real Robot Joint Friction Identification (TL-GMS JAKA MiniCobo, 30 Hz, with `temperature` + `load` + 64-step warm-start)
| Dataset Split | RMSE (N·m) | MAE (N·m) | $R^2$ |
| :--- | :---: | :---: | :---: |
| **J2 Validation** (`J2_validation.csv`, 172 segments) | **0.5847** | **0.3554** | **0.9604** |
| **J2 Real-Time Raw Trial** (`J2_robot_trial.csv`, 54,900 unfiltered pts, zero-shot) | **0.9765** | **0.5918** | **0.9269** |
| **J3 Validation** (`J3_development.csv`, 34 segments) | **0.2312** | **0.1827** | **0.9844** |

### Closed-Loop 6-DoF MuJoCo Stribeck Friction Compensation (`closed_loop_eval.py`)
- **Friction-induced tracking error vs. ideal**: reduced by **29.8%** (`0.0172` → `0.0121 rad` RMSE) after 40 epochs on a single 1.2 s excitation trajectory.

---

## 3. Repository Structure & Usage

```bash
# Run full test suite (18 tests: SDE, kinematics, real-data loaders, closed-loop MuJoCo)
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
- [mujoco_bridge.py](mujoco_bridge.py) — `MuJoCoArmBridge` with computed torque (`M(q)q̈_d + qfrc_bias`) & SDE friction
- [kinematics.py](kinematics.py) — Differentiable 1-DoF, 2-DoF (XY), and 6-DoF FK / Jacobian / IK
- [train_real_data.py](train_real_data.py) — Loaders & trainers for TL-GMS (J2/J3) and NASA Robonaut
- [closed_loop_eval.py](closed_loop_eval.py) — Closed-loop MuJoCo Stribeck compensation benchmark
- [docs/index.html](docs/index.html) — Project overview web page
