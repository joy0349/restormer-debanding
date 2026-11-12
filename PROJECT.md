# Project: Restormer Debanding & Rolling Shutter Optimization

## Architecture
- **Raw Data Domain**: 4-channel linear Bayer RAW unpacked to `[0, 1]`, normalized with camera calibration pedestals (`black_level=1024`, `white_level=16383`), preserving sensor CFA alignment and EXIF metadata.
- **Directional Readout Alignment**: CMOS sensor row readout is along axis 0 of raw array. For horizontal captures (`Orientation: 1`), sensor rows match display rows. For portrait captures (`Orientation: 8`), processing runs on native sensor orientation before display rotation.
- **Wave Modeling**: Hybrid decomposition separating high-frequency periodic rolling shutter modulation from low-frequency 2D scene structures using Robust Trimmed-Median Log-Derivative estimation and FFT harmonic isolation.
- **Tiling & Blending**: Full-frame reconstruction using vertical strip processing with smooth-step/Hann overlap cross-fading, preserving global exposure without per-strip DC offsets or boundary truncation.
- **Neural Network**: Restormer U-Net (4 levels, MDTA attention, GDFN feed-forward) operating on RAW strips with global physical wave context (`reg_osc`).

## Feature Inventory
| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| F1 | Full-Frame RAW Inference & Seam Elimination | Full-frame inference with smooth overlap blending, fixing per-strip DC offset drift and boundary stride clamping seams | M2 | Survey (Explorer 1) |
| F2 | Artifact Elimination & Window-Leakage Protection | Robust Trimmed-Median Log-Derivative estimator and spatial edge gating to eliminate horizontal black bars, streak artifacts, and window leakage | M2 | Survey (Explorer 1, 2) |
| F3 | EXIF Orientation & CFA Quad Preservation | EXIF orientation tag handling, sensor readout row alignment, and bit-for-bit Bayer pack/unpack invertibility | M2 | Survey (Explorer 1, 2) |
| F4 | Low-Frequency Wave Optimization ($\lambda \ge 450$ rows) | Adaptive trend filter ($W \ge 2049$) and FFT harmonic synthesis to resolve low-frequency rolling shutter waves without altering 2D lighting | M3 | Survey (Explorer 1, 2, 3) |
| F5 | Quantitative Benchmarking & Multi-Sample Evaluation Suite | Comprehensive test harness: FFT harmonic power reduction, static noise difference bounds ($\le 3.0$ DL), side-by-side comparisons, 100% crops | M1 | Survey (Explorer 2) |
| F6 | Actionable Retraining & Fine-Tuning Formulation | Verified YAML training configuration, full-height slices ($H=3168, W=32$), loss formulation, RTX 4070 Laptop (8GB VRAM) compute budget (~3.9h) | M4 | Survey (Explorer 3) |
| F7 | Final E2E Integration & Acceptance Verification | Full benchmarking run across test captures, 100% E2E test pass, and validation against all acceptance criteria | M5 | Survey / ORIGINAL_REQUEST |

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| M1 | E2E Testing Track | Automated test runner, 4-tier test cases, FFT harmonic verification, pixel difference checker, TEST_READY.md | none | DONE |
| M2 | Pipeline Core & Artifact Elimination | Fix horizontal black bars, window leakage, strip DC seams, stride clamping, and EXIF orientation in inference pipeline | none | IN_PROGRESS |
| M3 | Low-Frequency Rolling Shutter Optimization | Implement adaptive trend filter & FFT harmonic synthesis for $\lambda \ge 450$ rows (e.g. SDIM2718.DNG) | M2 | PLANNED |
| M4 | Retraining & Fine-Tuning Formulation | Produce actionable training plan & YAML config for RTX 4070 Laptop 8GB VRAM | M3 | PLANNED |
| M5 | Final E2E Integration & Verification | Execute full test suite against all captures, generate crops & comparisons, confirm all acceptance criteria | M1, M2, M3, M4 | PLANNED |

## Interface Contracts
### Raw Pipeline ↔ Model Inference (`dng_dataset.py` / `boosted_debanding_pipeline.py`)
- **Input**: Linear RAW Bayer image `(H, W)`, EXIF metadata dictionary (`Orientation`, `black_level`, `white_level`, `cfa_pattern`).
- **Unpacked Tensor**: `(1, 4, H//2, W//2)` normalized to `[0.0, 1.0]`. Sensor readout rows always along dimension -2.
- **Output**: Denoised/debanded RAW tensor `(1, 4, H//2, W//2)` re-packed to `(H, W)` 14-bit unsigned integer DNG with identical black/white levels and original EXIF metadata preserved.

### Tiling & Strip Stitching (`boosted_debanding_pipeline.py`)
- **Strip Width**: `strip_w = 256` or `512`, `overlap = 64` or `128`.
- **Exposure Invariance**: Residual delta applied directly; no strip-local mean subtraction (`delta - delta.mean()`). Global DC exposure anchor maintained across full frame.
- **Blending Weights**: Smooth-step polynomial $w(x) = 3x^2 - 2x^3$ or Hann window along horizontal axis; uniform weight 1.0 along vertical axis.

### Test Harness ↔ Pipeline (`evaluate_debanding.py` / `tests/`)
- **Metric 1: FFT Harmonic Suppression**: Measure vertical PSD peak ratio at primary rolling shutter frequency before vs after debanding (must be $> 10\text{ dB}$ suppression).
- **Metric 2: Non-Banded Region Difference**: Max absolute pixel difference on static non-banded scene regions $\le 3.0$ digital levels (on 8-bit scale).
- **Metric 3: Seam & Streak Detection**: Horizontal and vertical gradient variance across strip boundaries must show zero step discontinuity.

## Code Layout
- `boosted_debanding_pipeline.py`: Main enhanced inference pipeline, robust 1D profile estimator, strip tiling and blending.
- `run_boosted_evaluation.py`: High-level evaluation and comparison script.
- `basicsr/models/archs/restormer_arch.py`: Restormer architecture, exposure preservation logic.
- `basicsr/data/dng_dataset.py`: DNG RAW loading, Bayer packing/unpacking, EXIF orientation handling.
- `evaluate_debanding_suite.py`: E2E test harness and quantitative verification tool.
- `options/train/debanding/train_restormer_debanding_fullheight.yml`: Full-height slice fine-tuning configuration.
- `TRAINING_PLAN.md`: Retraining specification document.
