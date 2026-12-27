# Reference-Grounded Hyperrealism Iteration Report

Closed-loop optical refinement across **Baseline (Untouched Upstream)** → **Iteration 1** → **Iteration 2** → **Iteration 3 (Final)**, evaluated against real dawn woodland Red Fox reference targets ([`config/reference_fox_targets.json`](../config/reference_fox_targets.json)) and zoological ground-truth measurements ([`config/zoological_reference_facts.json`](../config/zoological_reference_facts.json)).

## 1. Iteration-by-Iteration Quantitative Trajectory

| Iteration | Mean Photoreal Score | Ultra-Real Passes | Portrait Face Score (`β`) | Portrait Muzzle Score (`ringing`) | Motion Lab Score (`lowpoly risk`) | Mean Coat Russet CIELAB `ΔE` |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (Upstream Field)** | **91.67** | 2/4 | 86.66 (`β=3.20`, PASS_CINEMA) | 95.09 (`ring=24.9`) | 86.97 (`risk=0.2992`, PASS_CINEMA) | 14.29 |
| **Iter 1** | **96.16** | 3/4 | 94.17 (`β=3.04`, PASS_CINEMA) | 95.51 (`ring=20.9`) | 95.91 (`risk=0.0261`, PASS_ULTRAREAL) | 19.23 |
| **Iter 2** | **96.51** | 3/4 | 95.53 (`β=2.97`, PASS_CINEMA) | 95.48 (`ring=20.3`) | 95.90 (`risk=0.0262`, PASS_ULTRAREAL) | 18.27 |
| **Iter 3 (Final)** | **96.74** | 4/4 | 96.37 (`β=2.91`, PASS_ULTRAREAL) | 95.49 (`ring=20.1`) | 95.90 (`risk=0.0262`, PASS_ULTRAREAL) | 17.36 |

## 2. Parameter Adjustments Across Closed-Loop Iterations

### Baseline (Upstream Field)
- Untouched upstream baseline render captured before Marschner/cornea/rhinarium/PBR upgrades.

### Iter 1
- Activated Marschner dual-lobe keratin (R + TRT), 4-band agouti strand pigmentation, Worley hair-clump micro-noise, backlit crimson-amber ear SSS, IOR 1.376 cornea + tear meniscus + twilight Tapetum lucidum, wet cobblestone rhinarium clearcoat, catchlit whiskers, CC0 Poly Haven woodland PBR maps, smooth sculpted mossy rocks, and ACESFilmicToneMapping.

### Iter 2
- portrait_face beta=3.04 > 2.82 -> tightened dofScale to 0.223 & boosted clumpStrength to 0.32
- Coat L*=55.8 brighter than ref 39.8 -> deepened agoutiRootDark=0.52, shadowDepth=0.9
- Coat a*=16.6 / chroma risk=0.000 -> tempered coatWarmth=1.005
- Ringing ratio muzzle=20.9 / motion=14.6 -> balanced agoutiTipDark=0.78 & medullaRim=0.4

### Iter 3 (Final)
- portrait_face beta=2.97 > 2.82 -> tightened dofScale to 0.16 & boosted clumpStrength to 0.36
- Coat L*=55.4 brighter than ref 39.8 -> deepened agoutiRootDark=0.48, shadowDepth=0.94
- Coat a*=16.3 / chroma risk=0.000 -> tempered coatWarmth=0.98
- Ringing ratio muzzle=20.3 / motion=14.5 -> balanced agoutiTipDark=0.84 & medullaRim=0.36
- Final optical polish: earSSSStrength=0.77, meniscusStrength=1.58

## 3. Zoological Morphometric Rig Compliance (All 7 Species)

- **Species Audited:** 7 (`fox`, `dog`, `cat`, `bear`, `squirrel`, `otter`, `capybara`)
- **Mean Forelimb Segment Ratio MAE (Rig vs Osteology):** `0.0916`
- **Pupil Morphology Matches (Vertical-Slit vs Round):** `7/7`

## 4. Visual Before / After Plates

- Portrait Close-Up: [`media/hyperreal_before_after_portrait.png`](../media/hyperreal_before_after_portrait.png)
- Motion Lab Woodland Trot: [`media/hyperreal_before_after_motion.png`](../media/hyperreal_before_after_motion.png)

## 5. Reproduce

```sh
python3 -m tools.reference_hyperreal_loop --iterations 3
```
