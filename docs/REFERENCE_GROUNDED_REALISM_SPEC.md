# Reference-Grounded Quadruped Hyperrealism Specification

This specification anchors every optical, material, morphometric, and biomechanical upgrade in `fieldwork-quadrupeds` to measured zoological facts, physical optics, and reference photography stored in [`config/zoological_reference_facts.json`](../config/zoological_reference_facts.json) and [`config/reference_fox_targets.json`](../config/reference_fox_targets.json).

---

## 1. Biophysical & Optical Governing Equations

### 1.1 Alpha-Keratin Dual-Lobe Fur Reflectance (Marschner / Yan Fur Model)
Mammalian coat fibers are dielectric cylinders of alpha-keratin (`IOR = 1.55`, Fresnel normal reflectance `F_0 = ((n-1)/(n+1))^2 = 0.0465`) wrapped in imbricated cuticle scales tilted `-4°` to `-7°` toward the follicle root (`alpha_cuticle`). Single-lobe Kajiya-Kay shading collapses primary and internal reflections onto one white highlight, giving digital coats a chalky or plastic sheen.

In `src/fibers.mjs` (activated cleanly in the **`hyperreal`** finish and refined across portrait shading), we decompose fiber reflectance into:

1. **Primary Surface Lobe (`R`)**: Shifted along the strand tangent `T` toward the root (`T_R = normalize(T + 2 * sin(alpha_R) * N)`), uncolored by melanin (`F(V·H)` white/sunlit cuticle glint).
2. **Secondary Melanin-Tinted Internal Lobe (`TRT`)**: Transmitted through the cortex, reflected off the far cortex wall and medullary air vacuoles, and shifted toward the tip (`T_TRT = normalize(T - 1.5 * sin(alpha_R) * N)`), tinted by square-root melanin absorption (`exp(-sigma_a * path)` approximated via saturated chromophore color `pow(base, 0.65)`).
3. **Medullary Forward / Rim Scatter (`TT` / `M_med`)**: Canids (*Vulpes vulpes*) and sciurids (*Sciurus vulgaris*) exhibit high medulla-to-fiber diameter ratios (`0.48–0.56`), creating intense golden-amber rim haloing when backlit (`pow(max(0, dot(-L_key, V)), 3.0)` + `L_edge` grazing rim).

**Citations:**
- Marschner et al. (2003), *Light Scattering from Human Hair Fibers*, ACM SIGGRAPH / TOG 22(3):780–791.
- d'Eon et al. (2011), *An Energy-Conserving Hair Reflectance Model*, EGSR 2011.
- Yan et al. (2015), *Physically-Accurate Fur Reflectance: Modeling, Measurement and Rendering*, ACM TOG 34(6):185.

### 1.2 Four-Band Agouti Strand Pigmentation & Multi-Scale Hair-Clump Micro-Noise
Wild mammalian guard hairs rarely have uniform shaft color. Across `vAge ∈ [0, 1]` from root to tip (modulated so leukistic white bib/cheek/tail-tag fur remains crisp cream-white):
- **0.00–0.28 (Root)**: Dark slate-grey eumelanin shadow base (adds coat depth and eliminates chalky undercoat bleed).
- **0.28–0.48 (Sub-band)**: Warm buff/cream pheomelanin transition.
- **0.48–0.84 (Mid-shaft)**: Saturated species chromophore (e.g., russet-amber pheomelanin in *Vulpes vulpes*).
- **0.84–1.00 (Guard Tip)**: Dark eumelanin ticking on dorsal guard hairs (`guard_mask`), breaking up silhouette uniformity naturally.

Multi-scale cellular Worley / smooth value clumping operates strictly in bind space (`vBind`) along the groomed comb tangent, matching natural coat frequency scaling (`P(f) ∝ 1 / f^beta`, `beta ∈ [2.3, 2.8]`) with zero rainbow/fractal distortion.

### 1.3 Backlit Ear Pinna Vascular Subsurface Scattering (SSS)
In thin-eared mammals (*Vulpes vulpes*: `1.5–2.2 mm`; *Felis catus*: `1.2–1.8 mm`; *Sciurus vulgaris*: `0.8–1.2 mm`), auricular cartilage and dense dermal capillaries transmit backlit long-wavelength light (`sigma_t ≈ [0.55, 1.85, 3.2] mm^-1`), yielding deep crimson-amber inner-pinna translucency (`tint ≈ [0.88, 0.28, 0.08]`) when illuminated from behind or above.

### 1.4 Corneal Optical Refraction, Tear Meniscus & `Tapetum lucidum`
Implemented across both the high-precision portrait eye (`src/cornea.mjs`) and the full-body eye (`src/optics.mjs`):
- **Corneal Stroma Refraction**: `IOR = 1.376` (`n_air / n_cornea = 0.7267`), Schlick Fresnel `F_0 = 0.0250` over pre-corneal tear film (`IOR = 1.337`, `F_0 = 0.0208`).
- **Wet Lower-Eyelid Tear-Film Meniscus**: Narrow concave fluid pool along the lower lid margin (`roughness ~ 0.03`), producing an interrupted bright specular ribbon modulated by upper-lid occlusion.
- **Radial Iris Collagen Stroma**: Multi-frequency angular fibers, crypt depressions, collarette ridge relief, and deep dark limbal ring.
- **Luminance-Reactive Pupil & `Tapetum lucidum`**: Preserves vertical-slit pupils in *Vulpes vulpes* and *Felis catus* (Banks et al., *Science Advances* 2015) vs round pupils in *Canis*, *Ursus*, *Lontra*, *Sciurus*, and *Hydrochoerus*. In tapetum-bearing species (`fox`, `dog`, `cat`, `bear`, `otter`), dim ambient light (`lux < 0.7`) and near-coaxial viewing trigger subtle amber-gold / emerald retro-reflection inside the dark pupil (Ollivier et al., *Vet. Ophthalmol.* 2004).

### 1.5 Wet Rhinarium (Nose Leather) & Catchlit Vibrissae
Mammalian rhinaria (*Vulpes*, *Canis*, *Ursus*, *Lontra*) feature polygonal epidermal dermatoglyphics (`0.38–1.30 mm` domes) coated by serous nasal-gland fluid:
- **Raised polygonal domes**: Wet glossy specular (`roughness = 0.12–0.18`), clearcoat grazing Fresnel (`IOR = 1.345`).
- **Inter-polygonal troughs**: Matte dark crevices (`roughness = 0.38–0.52`), creating tactile macro detail without silhouette distortion.
- **Muzzle & Labial Taper**: Smooth fur length transition and dark mucosa lip shading eliminate high-frequency stipple ringing at the nose-fur and mouth margins.
- **Catchlit Mystacial & Superciliary Whiskers**: Semi-translucent keratin vibrissae with anisotropic sunlit specular edge catchlights rather than flat matte dark wires.

### 1.6 Froude Dynamic Similarity & Cross-Species Gait Scaling
By Alexander & Jayes (1983), quadrupedal mammals transition gaits at dynamically similar **Froude numbers**:
$$\mathrm{Fr} = \frac{v^2}{g L_{\mathrm{leg}}}, \quad g = 9.80665\,\mathrm{m/s^2}$$
- Optimal walk: $\mathrm{Fr} \approx 0.25$
- Walk → Trot transition: $\mathrm{Fr} \approx 0.50 \implies v_{\mathrm{wt}} = \sqrt{0.5\, g\, L_{\mathrm{leg}}}$
- Trot → Gallop/Bound transition: $\mathrm{Fr} \in [2.0, 2.5]$
- Dimensionless stride length scaling: $\lambda / L_{\mathrm{leg}} \approx 2.3\,\mathrm{Fr}^{0.30}$

---

## 2. Species Reference Ground-Truth Table (All 7 Fieldwork Profiles)

| Species | Scientific Name | Mass (kg) | Functional Leg `L` (m) | Walk→Trot `v` (`Fr=0.5`) | Guard Hair (mm / µm) | Pupil Shape | Tapetum | Wet Nose Roughness | Ear Thickness / SSS | Coat `1/f^β` Target |
|---|---|---:|---:|---:|---|---|---|---|---|---|
| **Red fox** | *Vulpes vulpes* | 3.5–8.5 | 0.36 | 1.33 m/s | 45–75 / 55–90 | Vertical slit | Gold-amber | 0.14 | 1.7 mm / High (0.62) | 2.30–2.75 |
| **Shepherd dog** | *Canis lupus familiaris* | 24–40 | 0.56 | 1.66 m/s | 35–65 / 70–120 | Round | Yellow-green | 0.15 | 2.4 mm / Med (0.42) | 2.35–2.75 |
| **Domestic cat** | *Felis catus* | 3.2–5.5 | 0.23 | 1.06 m/s | 22–38 / 45–75 | Vertical slit | Bright green-gold | 0.16 | 1.4 mm / High (0.68) | 2.40–2.80 |
| **Brown bear** | *Ursus arctos* | 130–360 | 0.92 | 2.12 m/s | 75–125 / 95–150 | Round | Green-gold | 0.17 | 3.8 mm / Low (0.22) | 2.25–2.70 |
| **Red squirrel** | *Sciurus vulgaris* | 0.25–0.38 | 0.085 | 0.65 m/s | 14–26 / 38–60 | Round | None (diurnal) | 0.18 | 1.0 mm / High (0.72) | 2.30–2.75 |
| **River otter** | *Lontra canadensis* | 5–14 | 0.22 | 1.04 m/s | 18–26 / 50–85 | Round | Green-amber | 0.12 | 2.2 mm / Low (0.28) | 2.45–2.80 |
| **Capybara** | *Hydrochoerus hydrochaeris* | 35–66 | 0.48 | 1.53 m/s | 45–95 / 120–195 | Round | None (diurnal) | 0.18 | 2.5 mm / Med (0.36) | 2.30–2.75 |

---

## 3. Woodland Scanned PBR Material Grounding
Procedural flat-shaded dodecahedra and un-textured ground planes trigger elevated low-poly facet risk (`0.299` in baseline Motion Lab captures). Replacing them with:
- Smooth displaced geometry (`IcosahedronGeometry(1, 3)` with continuous vertex normals),
- CC0 scanned Poly Haven PBR albedo/normal/roughness maps (`assets/pbr/forest_ground_*`, `assets/pbr/mossy_rock_*`, `assets/pbr/bark_willow_*`), and
- Photographic **ACES Filmic Tone Mapping** (`THREE.ACESFilmicToneMapping`)

brings both close-up portrait and full-body woodland motion captures into the **`PASS_ULTRAREAL`** optical tier while preserving 100% offline/fallback compatibility.
