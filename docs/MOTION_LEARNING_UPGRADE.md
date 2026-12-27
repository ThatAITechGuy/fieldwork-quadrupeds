# Motion Learning Upgrade (V2): Reference-Grounded Physics-Informed Dynamics & Cross-Species Froude Transfer

This study documents **`tools/motion_learning_v2.py`**, a strictly causal, physics-informed upgrade to Fieldwork's documented paw-trajectory forecasting benchmark ([`docs/forecast.md`](forecast.md)) plus a multi-animal **`MANN-Lite`** zero-shot cross-species gait transfer proof grounded in [`config/zoological_reference_facts.json`](../config/zoological_reference_facts.json).

All numbers below are verified deterministically and saved in [`studies/motion_learning_v2_benchmark.json`](../studies/motion_learning_v2_benchmark.json). The original baseline implementation ([`tools/forecast.py`](../tools/forecast.py)) and evidence ledger ([`studies/forecast.json`](../studies/forecast.json)) remain 100% untouched for byte-for-byte reproducibility.

---

## 1. Root-Cause Diagnosis of the Baseline Linear Forecast (`24.18 px` at 100 ms)

In the original snow-walk experiment (`snow-flight.csv` frames 6–47 → `snow-later.csv` frames 96–145), ordinary least squares regressed 3-frame displacement linearly on `[dx, dy, family]` with zero ridge penalty (`h=3`). Two physical failure modes limited accuracy:

1. **Unconditional Swing Bias During Ground Stance:** The baseline `h=3` model had an intercept of **`+80.59 px`**, so even when a paw was planted stationary on the snow (e.g., Fore A at frame 104: `dx = -7 px`, `dy = -1 px`), it predicted a massive forward swing (`+79.5 px`), producing the documented **`75.78 px` worst miss** (`104 → 107`).
2. **Pixel-Scale Non-Invariance Across Shot Speed / Camera Pan Changes:** Early training bursts (`frames 6–47`) exhibit peak swing speeds of `~35–38 px/frame` (fore) and `~24–25 px/frame` (hind), whereas later bursts (`frames 96–145`) reach `~44–47 px/frame` (fore) and `~36–39 px/frame` (hind). A rigid pixel-space linear model cannot rescale dynamically with body speed or camera pan.

---

## 2. Physics-Informed Architecture (`tools/motion_learning_v2.py`)

Preserving the **exact same strictly causal protocol** (`train` frames 6–26 → `validation` frames 28–47 → refit on early 6–47 → frozen evaluation on `later` 96–145, zero refitting on later frames, zero interpolation of missing observations):

1. **Dimensionless Froude-Style Causal Velocity Scaling (`V_ref(t)`):**
   In a single forward pass over observations strictly `<= origin`, an empirical-Bayes 90th-percentile estimator updates the local active swing speed scale `V_ref_fam(t)` from prior completed swing frames (`dx > 12 px`), shrunk toward the early training prior (`prior_weight = 4.0`). All dynamics operate in dimensionless speed units `u = dx / V_ref(t)`.
2. **Continuous Stance-to-Swing Cycloidal Gait Limit Cycle (`phi ∈ [-π, π]`):**
   Maps instantaneous `(dx, dy)`, causal acceleration `ax` (when `t-2` is observed), and consecutive stance dwell count onto a unified periodic phase:
   - **Stance contact (`phi < 0` or `phi > π`):** Foot-contact locking holds horizontal velocity near camera-pan drift while advancing phase monotonically with stance dwell and upward toe-off lift (`-dy > 0`).
   - **Active swing (`phi ∈ [0, π]`):** Integrates the analytical cycloidal velocity arc $v_x(\phi) = V_{\mathrm{peak}}\sin^2(\phi)$, $v_y(\phi) = -H_{\mathrm{lift}}\sin(2\phi)$ forward across `step = 1..h`, guaranteeing **multi-step horizon consistency** across 33 ms, 67 ms, and 100 ms.
3. **Regularized Harmonic Residual Ridge:**
   On top of the 8-parameter physical rollout (jointly fit on early training bursts), a strongly L2-regularized Ridge residual over `[u, dy, family, 1 - in_swing, sin(φ), cos(φ), sin(2φ), cos(2φ)]` is selected strictly on early validation (`λ = 16.0` for `h=1`, `4.0` for `h=2`, `64.0` for `h=3`) and smoothly gated by swing probability so stance-locked paws are not pulled forward by swing residuals.

---

## 3. Exact Holdout Benchmark Results (`snow-later.csv`, Frames 96–145)

Every single one of the **87 holdout windows (`33 + 27 + 27`)** passed an automated **strict prefix-causality assertion** verifying that truncating `snow-later.csv` to `frame <= origin` reproduces the exact floating-point V2 prediction bit for bit.

| Horizon | Windows | Hold Last | Constant Velocity | Mean Drift | Baseline Learned (`forecast.py`) | **V2 Physics-Informed (`motion_learning_v2.py`)** | Improvement vs Baseline | Worst Miss (Baseline → V2) | Wins vs Mean Drift (Baseline → V2) | Wins vs Baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1 frame (33 ms)** | 33 | 19.64 px | 10.52 px | 14.53 px | 9.00 px | **6.53 px** | **-27.48%** | 19.01 → 22.08 px | 28/33 → **28/33** | **23/33** |
| **2 frames (67 ms)** | 27 | 49.36 px | 27.99 px | 26.30 px | 21.58 px | **11.77 px** | **-45.46%** | 49.79 → **25.50 px** | 18/27 → **21/27** | **20/27** |
| **3 frames (100 ms)** | 27 | 85.98 px | 58.98 px | 28.32 px | 24.18 px | **18.99 px** | **-21.45%** | 75.78 → **50.20 px** | 17/27 → **20/27** | **18/27** |

### Per-Limb Breakdown at 100 ms (`h = 3`, 27 Holdout Windows)

| Limb | Windows | Mean Drift | Baseline Learned | **V2 Physics-Informed** | Notes |
|---|---:|---:|---:|---:|---|
| **Fore A** (`leg 0`) | 6 | 43.27 px | 34.14 px | **20.78 px** | Stance-contact lock eliminates premature swing teleport at frame 104→107 |
| **Fore B** (`leg 1`) | 4 | 27.93 px | **19.57 px** | 33.51 px | Honest failure case: frame 97→100 enters burst mid-transition before stance dwell accrues |
| **Hind A** (`leg 2`) | 7 | 19.24 px | 20.61 px | **17.64 px** | Now beats Mean Drift (`17.64 < 19.24 px`), whereas baseline lost (`20.61 > 19.24 px`) |
| **Hind B** (`leg 3`) | 10 | 25.88 px | 22.55 px | **13.07 px** | Dimensionless speed scaling tracks fast later hind swings accurately (`-42%` error) |

---

## 4. Multi-Animal Bio-Kinematic `MANN-Lite` Cross-Species Gait Transfer

To demonstrate physically grounded motion transfer across all quadruped scales in Fieldwork, `tools/motion_learning_v2.py` also trains a **4-Expert Mode-Adaptive Neural Network (`MANN-Lite`)** strictly on the **Red Fox** (`Vulpes vulpes`, `L_leg = 0.36 m`) in dimensionless Froude coordinates (`Fr = v^2 / (g * L_leg)`, `v* = v / sqrt(g * L_leg)`), then evaluates **zero-shot transfer** (zero retraining) on **Shepherd Dog**, **Domestic Cat**, **River Otter**, and **Brown Bear** using only measured zoological leg lengths, duty factors, and rig clearance ratios from `config/zoological_reference_facts.json` and `config/profiles.json`.

### Zero-Shot Trot Transfer (`Fr = 1.15`) — Trained Strictly on Red Fox

| Species | Functional Leg `L` (m) | Walk→Trot `v` (`Fr=0.5`) | Naive Velocity RMSE | **Froude MANN-Lite Velocity RMSE** | Velocity Error Reduction | Naive Clearance RMSE | **Froude MANN-Lite Clearance RMSE** | Clearance Error Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Red fox** *(source)* | 0.36 | 1.329 m/s | 0.1103 m/s | 0.1103 m/s | — | 0.1120 cm | 0.1120 cm | — |
| **Shepherd dog** *(zero-shot)* | 0.56 | 1.657 m/s | 0.8323 m/s | **0.1182 m/s** | **-85.80%** | 2.8256 cm | **0.1514 cm** | **-94.64%** |
| **Domestic cat** *(zero-shot)* | 0.23 | 1.062 m/s | 0.6912 m/s | **0.0713 m/s** | **-89.68%** | 1.3139 cm | **0.0400 cm** | **-96.96%** |
| **River otter** *(zero-shot)* | 0.22 | 1.039 m/s | 0.7784 m/s | **0.1060 m/s** | **-86.38%** | 1.1978 cm | **0.0973 cm** | **-91.87%** |
| **Brown bear** *(zero-shot)* | 0.92 | 2.124 m/s | 2.1729 m/s | **0.2090 m/s** | **-90.38%** | 3.6414 cm | **0.2822 cm** | **-92.25%** |
| **Unseen 4-Species Mean** | — | — | **1.1187 m/s** | **0.1261 m/s** | **-88.73%** | **2.2447 cm** | **0.1427 cm** | **-93.64%** |

*Honest limitation at walk (`Fr = 0.25`):* On the plantigrade Brown Bear (`duty_factor = 0.70` vs Fox `0.64`), duty-factor shift outside the training range yields smaller gains (`1.1524 vs 1.4497 m/s`, `-20.51%`), highlighting why multi-species training should span both digitigrade and plantigrade duty factors.

## 5. Reproduce

```sh
python3 -B -m tools.motion_learning_v2
```
