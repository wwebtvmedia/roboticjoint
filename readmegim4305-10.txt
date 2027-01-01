====================================================================
STEADYWIN GIM4305-10 — END-TO-END WORKFLOW (readmegim4305-10.txt)
====================================================================

1. WIRE & BRING UP SOCKETCAN (1 Mbps)
--------------------------------------------------------------------
See GIM4305_CONNECTION_SCHEMA.md for the full wiring diagram.

  - Connect 24V DC + GND and twisted-pair CAN_H / CAN_L to your
    USB-to-CAN adapter (with 120 Ohm termination at both bus ends).
  - Install python-can and bring up can0:

      pip install python-can
      sudo ip link set can0 up type can bitrate 1000000

  - Verify the script offline before powering the motor:

      python3 gim4305_can.py --mode control --dry-run --duration 1.0


2. RECORD EXCITATION DATA ON YOUR GIM4305-10
--------------------------------------------------------------------
Do NOT reuse JAKA MiniCobo checkpoints (best_tlgms_torque.pt) directly
on the GIM4305-10: each motor/gearbox has its own friction signature.

Record a 20 s multi-sine excitation run at 100 Hz (dt = 0.01):

  python3 gim4305_can.py --mode record --channel can0 --motor-id 0x01 \
    --out-csv data/gim4305_train.csv --duration 20 --dt 0.01

This logs: time, dt, q2, velocity, tau_meas, valid, reset.
(If carrying a payload or without direct torque feedback, compute
 target = tau_meas - J * qdd - g(q) as described in howtotraintrue.txt.)


3. TRAIN LatentSDESystem ON YOUR GIM4305-10 DATA
--------------------------------------------------------------------
Use --tau-max 3.5 (matching the GIM4305-10 ~3.5-3.8 N*m peak torque):

  python3 train_real_data.py --dataset tlgms-torque --joint q2 \
    --path data/gim4305_train.csv --epochs 15 --tau-max 3.5

This saves your motor-specific checkpoint to:
  checkpoints/best_tlgms_torque.pt


4. RUN REAL-TIME CLOSED-LOOP FRICTION COMPENSATION
--------------------------------------------------------------------
Start conservatively with --comp-scale 0.3 (30% of predicted friction)
and verify tracking stability before increasing toward 1.0:

  python3 gim4305_can.py --mode control --channel can0 --motor-id 0x01 \
    --ckpt checkpoints/best_tlgms_torque.pt --comp-scale 0.3 \
    --duration 10 --dt 0.01

Control loop summary (see gim4305_can.py):
  1. Encodes initial (pos0, vel0) into latent state z.
  2. At each 100 Hz step, predicts tau_f = model.predict_friction(z, omega),
     clamps to +-tau_limit, and sends it as feedforward torque t_ff
     alongside (p_des, v_des, kp, kd) in MIT CAN mode.
  3. Updates z = model.latent_step(z, omega_new, noise=False).
  4. Always sends CMD_EXIT_MOTOR (FF..FD) in finally on exit or Ctrl+C.
