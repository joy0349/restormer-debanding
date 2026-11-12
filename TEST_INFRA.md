# Test Infrastructure Specification: Restormer Debanding & Rolling Shutter Optimization

## 1. Overview & Architecture
The Restormer Debanding Test Infrastructure provides an automated, requirement-driven, opaque-box end-to-end verification harness. It evaluates rolling shutter debanding, visual artifact elimination, Bayer CFA quad alignment, and EXIF metadata preservation across native horizontal and portrait captures.

The testing architecture is structured into a **4-Tier Verification Hierarchy**:
- **Tier 1: Feature Coverage (Core Functional & Interface Contracts)**: Validates bit-for-bit Bayer pack/unpack invertibility, EXIF metadata retention, sensor readout row orientation alignment, strip blending partition-of-unity, and global exposure anchor invariance.
- **Tier 2: Boundary & Corner Cases (Adversarial Stress & Robustness)**: Validates unaligned/odd image dimensions, extreme dynamic ranges (deep darks and saturation highlights), localized window/lamp leakage resistance (zero horizontal black bars), and static clean scene noise difference bounds ($\le 3.0$ digital levels).
- **Tier 3: Cross-Feature Integration (Frequency & Structural Verification)**: Validates vertical FFT harmonic power reduction across multi-frequency rolling shutter waves ($\lambda \approx 54, 220, 540$ rows), absence of spurious harmonics, strip boundary seam discontinuity metrics, and 2D spatial texture/edge preservation.
- **Tier 4: Real-World Captures (Full-Frame Benchmarking & Visual Suite)**: Benchmarks native Sigma fp L full-frame captures (`SDIM1637.DNG`, `SDIM1638.DNG`, `SDIM2623.DNG`, `SDIM2676.DNG`, `SDIM2718.DNG`), verifies physical harmonic suppression, measures static noise deviations, and generates side-by-side full-frame comparisons, 100% crops of flat walls and shadows, and 1D FFT power spectrum plots.

---

## 2. Requirement & Feature Coverage Matrix

| Requirement | Feature Description | Tier | Test File / Test Method | Acceptance Criteria |
| :--- | :--- | :--- | :--- | :--- |
| **R1** | Bit-for-bit Bayer CFA pack/unpack invertibility | Tier 1 | `tests/test_tier1_features.py:test_bayer_pack_unpack_exactness_all_patterns` | $\max \|I - \text{repack}\| == 0.0$ across RGGB, BGGR, GBRG, GRBG |
| **R1** | Bayer quad spatial alignment | Tier 1 | `tests/test_tier1_features.py:test_bayer_quad_spatial_alignment` | Exact $2 \times 2$ CFA quadrant correspondence |
| **R1, R3** | EXIF calibration and metadata preservation | Tier 1 | `tests/test_tier1_features.py:test_exif_metadata_and_calibration_tags` | Tags 274, 33422, 50714, 50717 strictly identical |
| **R1, R2** | Directional sensor readout row alignment | Tier 1 | `tests/test_tier1_features.py:test_sensor_row_readout_orientation` | Axis 0 short-axis readout invariant to display orientation |
| **R1** | Seamless tiling partition-of-unity | Tier 1 | `tests/test_tier1_features.py:test_partition_of_unity_blending_weights` | $\sum_k w_k(x) \equiv 1.0 \pm 10^{-6}$ across all columns |
| **R1** | Global exposure anchor invariance | Tier 1 | `tests/test_tier1_features.py:test_exposure_anchor_invariance` | Mean difference across adjacent strip overlaps $\le 0.5$ digital levels |
| **R1** | Arbitrary & unaligned image dimensions | Tier 2 | `tests/test_tier2_boundaries.py:test_arbitrary_and_unaligned_dimensions` | Seamless pad/unpad recovery on non-multiples of strip_w and 8 |
| **R1** | Extreme dynamic range numerical stability | Tier 2 | `tests/test_tier2_boundaries.py:test_extreme_dynamic_range_stability` | Zero NaNs, Infs, or zero-division exceptions in darks/saturation |
| **R1** | Window-leakage and lamp resistance | Tier 2 | `tests/test_tier2_boundaries.py:test_window_leakage_and_lamp_resistance` | Zero horizontal black bars: dark background drop $< 1.0$ digital level |
| **R1, R2** | Clean scene noise difference bound | Tier 2 | `tests/test_tier2_boundaries.py:test_clean_scene_noise_difference_bound` | $\max \|I_{\text{out}} - I_{\text{in}}\| \le 3.0$ digital levels (8-bit scale) |
| **R1, R2** | Synthetic high-frequency FFT harmonic suppression | Tier 3 | `tests/test_tier3_cross_feature.py:test_fft_harmonic_suppression_synthetic_high_freq` | $> 10\text{ dB}$ harmonic suppression at $\lambda \approx 54$ rows |
| **R1, R2** | Synthetic mid-frequency FFT harmonic suppression | Tier 3 | `tests/test_tier3_cross_feature.py:test_fft_harmonic_suppression_synthetic_mid_freq` | $> 10\text{ dB}$ harmonic suppression at $\lambda \approx 220$ rows |
| **R3** | Synthetic low-frequency FFT harmonic suppression | Tier 3 | `tests/test_tier3_cross_feature.py:test_fft_harmonic_suppression_synthetic_low_freq` | Harmonic suppression verification at $\lambda \ge 450$ rows |
| **R1** | Absence of spurious harmonic injection | Tier 3 | `tests/test_tier3_cross_feature.py:test_absence_of_spurious_harmonics` | No new non-fundamental peaks $> 1.0\text{ dB}$ above input background |
| **R1** | Boundary seam step discontinuity detection | Tier 3 | `tests/test_tier3_cross_feature.py:test_strip_boundary_seam_discontinuity_detector` | Mean seam step $< 1.0$ digital level, seam surge ratio $< 1.5$ |
| **R1** | 2D scene texture and edge preservation | Tier 3 | `tests/test_tier3_cross_feature.py:test_high_frequency_texture_preservation` | Structural similarity $\ge 0.98$ on 2D non-banded high-frequency features |
| **R2** | Real clean horizontal capture validation | Tier 4 | `tests/test_tier4_real_world.py:test_real_clean_identity_sdim1638` | $\max \|I_{\text{out}} - I_{\text{in}}\| \le 3.0$ digital levels on `SDIM1638.DNG` |
| **R2** | Real clean paired reference validation | Tier 4 | `tests/test_tier4_real_world.py:test_real_clean_identity_sdim2622` | $\max \|I_{\text{out}} - I_{\text{in}}\| \le 3.0$ digital levels on `SDIM2622.DNG` |
| **R2** | Real PWM flicker capture debanding | Tier 4 | `tests/test_tier4_real_world.py:test_real_val_sdim2676_pwm_harmonic_suppression` | Peak PSD harmonic reduction on `SDIM2676.DNG` |
| **R2** | Real mid-frequency capture debanding | Tier 4 | `tests/test_tier4_real_world.py:test_real_val_sdim2623_mid_freq_suppression` | Peak PSD harmonic reduction on `SDIM2623.DNG` |
| **R2, R3** | Real low-frequency rolling shutter capture | Tier 4 | `tests/test_tier4_real_world.py:test_real_val_sdim2718_low_freq_wave_analysis` | Identifies $\lambda = 540.4$ rows, measures wave suppression |
| **R1, R2** | Real severe AC ripple portrait capture | Tier 4 | `tests/test_tier4_real_world.py:test_real_test_sdim1637_portrait_short_axis_readout` | Evaluates `SDIM1637.DNG` along short axis (Orientation: 8) |
| **R2** | Multi-sample visual comparisons & 100% crops | Suite | `evaluate_debanding_suite.py` | Generates full-frame composites, shadow-lifted views, crops, spectra |

---

## 3. Mathematical Formulations & Acceptance Criteria

### 3.1 Criterion 1: Zero Synthetic Horizontal Bars, Streaks, and Boundary Seams
- **Gradient Step Variance Across Tiling Boundaries**:
  Let $I(y, x)$ be the debanded linear RAW array of height $H$ and width $W$. For a vertical tiling scheme with strip width $W_{\text{strip}}$ and overlap $W_{\text{overlap}}$, stitching boundaries occur at columns:
  $$x_k = k \cdot (W_{\text{strip}} - W_{\text{overlap}}) \quad \text{and} \quad x'_k = x_k + W_{\text{overlap}}$$
  The horizontal discrete derivative across column $x$ is:
  $$\nabla_x I(y, x) = I(y, x+1) - I(y, x)$$
  The boundary step discontinuity statistic $S(x)$ is defined as the absolute column-averaged step:
  $$S(x) = \left| \frac{1}{H} \sum_{y=1}^H \nabla_x I(y, x) \right|$$
  **Acceptance Gate**:
  - Boundary Mean Step: $S(x_{\text{boundary}}) \times 255.0 < 1.0\text{ digital levels}$.
  - Boundary Variance Surge: $\frac{\operatorname{Var}_y(\nabla_x I(y, x_{\text{boundary}}))}{\frac{1}{2}[\operatorname{Var}_y(\nabla_x I(y, x_{\text{boundary}}-4)) + \operatorname{Var}_y(\nabla_x I(y, x_{\text{boundary}}+4))] + \epsilon} < 1.5$.
- **Window-Leakage Horizontal Streak Check**:
  In a synthetic scene consisting of a uniform dark background $I_{\text{bg}} = 0.02$ with an embedded bright window $I_{\text{window}} = 0.95$ occupying rows $[y_1, y_2]$ and columns $[x_1, x_2]$:
  $$\Delta_{\text{streak}} = \max_{y \in [y_1, y_2]} \left| \frac{1}{x_1} \sum_{x=0}^{x_1-1} I_{\text{restored}}(y, x) - I_{\text{bg}} \right| \times 255.0$$
  **Acceptance Gate**: $\Delta_{\text{streak}} < 1.0\text{ digital levels}$ (Zero horizontal black bars carved into shadows).

### 3.2 Criterion 2: Max Absolute Pixel Difference on Non-Banded Scenes
On static, non-banded scene regions $R_{\text{clean}}$ (or clean reference frames):
$$\Delta_{\text{max}} = \max_{(y, x) \in R_{\text{clean}}} |I_{\text{restored}}(y, x) - I_{\text{clean}}(y, x)| \times 255.0$$
**Acceptance Gate**: $\Delta_{\text{max}} \le 3.0\text{ digital levels}$ (8-bit scale, equivalent to $\le 0.01176$ in normalized $[0, 1]$ linear RAW).

### 3.3 Criterion 3: Bayer Quad Alignment & EXIF Metadata Preservation
- **Bayer Invertibility**:
  Let $U = \operatorname{unpack\_bayer\_to\_4ch}(I, \text{pattern})$, and $R = \operatorname{pack\_4ch\_to\_bayer}(U, \text{pattern})$.
  **Acceptance Gate**: $\max |I - R| == 0.0$ (bit-for-bit exact invertibility).
- **EXIF Tags**:
  - Tag 274 (`Orientation`): Preserved identically.
  - Tag 33422 (`CFAPattern`): Preserved identically.
  - Tag 50714 (`BlackLevel`): Identical to camera calibration ($1024.0$).
  - Tag 50717 (`WhiteLevel`): Identical to ADC saturation ($16383.0$).

### 3.4 Criterion 4: Vertical FFT Harmonic Analysis
The rolling shutter scanline readout is along the sensor short axis (axis 0 of raw array). The 1D vertical profile is computed as:
$$P(y) = \frac{1}{W} \sum_{x=1}^W I(y, x)$$
Low-frequency scene illumination trend $T(y)$ is estimated with a broad window ($W \ge 513$). The zero-mean oscillatory wave profile is:
$$o(y) = (P(y) - T(y)) \cdot w_{\text{Hann}}(y)$$
The 1D Power Spectral Density (PSD) is:
$$\mathcal{S}(k) = |\operatorname{rfft}(o(y))|^2$$
Let $k_0 = \operatorname{argmax}_{k \ge k_{\text{min}}} \mathcal{S}_{\text{in}}(k)$ be the dominant banding harmonic frequency.
The harmonic suppression ratio in decibels (dB) is:
$$\Delta \text{PSD}(k_0) = 10 \log_{10} \left( \frac{\mathcal{S}_{\text{in}}(k_0)}{\mathcal{S}_{\text{out}}(k_0) + \epsilon} \right)$$
**Acceptance Gates**:
- Harmonic Suppression: $\Delta \text{PSD}(k_0) > 10.0\text{ dB}$ (over $90\%$ harmonic power reduction).
- Spurious Harmonic Injection: $\max_{k \ne k_0, k \ge k_{\text{min}}} \left[ 10 \log_{10}\left(\frac{\mathcal{S}_{\text{out}}(k)}{\mathcal{S}_{\text{in}}(k) + \epsilon}\right) \right] \le 1.0\text{ dB}$.

### 3.5 Criterion 5: Visual Evaluation Suite
The test harness generates:
1. Full-frame side-by-side PNG comparisons (Input vs Restored) oriented upright according to EXIF `Orientation`.
2. Shadow-lifted comparisons ($2.5\times$ stretch) exposing residual banding in deep shadows and flat walls.
3. 100% pixel-level crops ($600 \times 600$ to $900 \times 900$) of uniform walls and shadow details.
4. Quantitative 1D waveform profile and FFT power spectrum plots.

---

## 4. Test Runner & CLI Invocation

### 4.1 Standard Test Runner (Unittest)
Run all unit and integration tests under `tests/`:
```bash
/home/joy/miniconda3/envs/restormer/bin/python -m unittest discover tests
```

To run a specific tier:
```bash
# Tier 1: Feature Coverage
/home/joy/miniconda3/envs/restormer/bin/python -m unittest tests/test_tier1_features.py

# Tier 2: Boundary & Corner Cases
/home/joy/miniconda3/envs/restormer/bin/python -m unittest tests/test_tier2_boundaries.py

# Tier 3: Cross-Feature Integration
/home/joy/miniconda3/envs/restormer/bin/python -m unittest tests/test_tier3_cross_feature.py

# Tier 4: Real-World Captures
/home/joy/miniconda3/envs/restormer/bin/python -m unittest tests/test_tier4_real_world.py
```

### 4.2 Standalone E2E Evaluation Suite Runner (`evaluate_debanding_suite.py`)
Run the unified test harness with artifact and crop generation:
```bash
# Run full evaluation across all tiers and generate crops/spectra
/home/joy/miniconda3/envs/restormer/bin/python evaluate_debanding_suite.py --tier all --generate_crops --out_dir test_results

# Run on specific real captures
/home/joy/miniconda3/envs/restormer/bin/python evaluate_debanding_suite.py --tier 4 --samples SDIM1637,SDIM1638,SDIM2623,SDIM2676,SDIM2718 --generate_crops

# Output report format
/home/joy/miniconda3/envs/restormer/bin/python evaluate_debanding_suite.py --report_format both
```
