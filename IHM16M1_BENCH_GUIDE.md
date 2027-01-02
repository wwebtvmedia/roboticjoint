# Banc de Test BLDC Gimbal — STM32 Nucleo + X-NUCLEO-IHM16M1 (STSPIN830)

## 1. Caractéristiques Matérielles & Sécurité
- **Driver** : **STSPIN830** sur shield **X-NUCLEO-IHM16M1**
- **Tension d'alimentation ($V_S$)** : `7 V – 45 V DC` (**12 V DC recommandé** pour un petit moteur gimbal 3 fils afin de limiter l'échauffement des bobinages)
- **Courant continu max** : **1.5 A RMS** (limiteur de courant PWM intégré via `VREF` / potentiomètre)
- **Mode PWM par défaut** : **3-PWM** (`INU`, `INV`, `INW` + `ENU`, `ENV`, `ENW` ; le mode 6-PWM nécessite la modification des cavaliers 0 Ω)
- **Contrôles embarqués** :
  - **Bouton bleu `USER`** : Start / Stop ou bascule de régime
  - **Bouton noir `RESET`** : Reset matériel STM32
  - **Potentiomètre bleu `SPEED`** : consigne analogique de vitesse (ADC)
  - **ST-Link USB** : programmation SWD + port série virtuel (`/dev/ttyACM0` @ `115200` bauds)

---

## 2. Câblage du Banc

```text
  [ Alim 12V DC (2-3A) ]
       +12V      GND
        |         |
        v         v
  +-----------------------------------+
  |  X-NUCLEO-IHM16M1 (Bornier Vert)  |
  |   VIN   GND    U      V      W    |
  +----------------+------+------+----+
                   |      |      |
                   v      v      v
             [ Moteur BLDC Gimbal 3 fils ]

  [ STM32 Nucleo ] <-- USB-C / Mini-USB (ST-Link) --> [ PC (/dev/ttyACM0) ]
```

> **Précaution moteur Gimbal** : Un moteur gimbal a une faible résistance de phase. Commencez avec **12 V DC**, limitez le rapport cyclique (duty cycle <= 25–35 %) ou réglez la limitation de courant du STSPIN830 avant de lancer un balayage.

---

## 3. Firmware STM32 (X-CUBE-SPN16 / STM32CubeMX)
1. Téléchargez le pack officiel **X-CUBE-SPN16** (STSPIN830) via STM32CubeMX ou `st.com` (ou **X-CUBE-MCSDK** pour FOC / 3-PWM).
2. Configurez l'UART ST-Link (`115200` bauds) pour émettre une ligne CSV par pas de temps :
   ```text
   time_s,theta_rad,omega_rad_s,current_a,vbus_v,temp_c
   ```
   *(En boucle ouverte sinus/gimbal sans encodeur, `theta_rad` et `omega_rad_s` correspondent à l'angle/vitesse électrique ou mécanique estimée, et `current_a` est lu sur les shunts TSV994 de l'IHM16M1.)*

---

## 4. Lancement du Banc PC (`ihm16m1_bench.py`)

```bash
# 1. Test complet hors ligne (sans carte branchée) : génère un log, identifie l'axe & entraîne LatentSDE
python3 ihm16m1_bench.py --simulate --duration 8.0 --dt 0.01

# 2. Acquisition + validation sur la vraie carte Nucleo via ST-Link (/dev/ttyACM0)
python3 ihm16m1_bench.py --port /dev/ttyACM0 --baud 115200 --duration 15.0 --out-csv data/ihm16m1_log.csv
```

Le script :
1. Enregistre la télémétrie CSV depuis `/dev/ttyACM0` (ou simule un moteur gimbal 12V avec courbe de Stribeck).
2. Identifie automatiquement via `identify_axis.py` : retard pur, inertie $J_{\text{eff}}$, constante de couple $K_t$, les **6 paramètres Stribeck / Hersey**, et les gains PD (`K`, `D`).
3. Entraîne et valide un modèle **`LatentSDESystem` compact** (< 5 000 paramètres) et compare son `RMSE` / `R²` sur les 3 régimes (Boundary, Mixed, Hydrodynamic).
