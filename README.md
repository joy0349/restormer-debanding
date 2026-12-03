# Electronic Rolling Shutter (ERS) Debanding on Bayer RAW DNG Images using Restormer

**Author:** Joy

## 1. Project Description & Objective

Under periodic artificial illumination (e.g., 50/60 Hz AC mains producing 100/120 Hz flicker, or PWM-dimmed LEDs), CMOS sensors with electronic rolling shutters expose rows sequentially, producing severe horizontal luminance and chromatic scanline banding.

**Objective:** Restore banded **linear Bayer RAW DNG** images prior to ISP demosaicing, preserving sensor dynamic range, CFA alignment, and EXIF metadata while suppressing periodic rolling-shutter harmonics without degrading static scene detail.

## 2. Repository Structure

```text
├── data/               # Dataset directory & download/preparation instructions
├── notebooks/          # Interactive Jupyter notebooks (debanding_demo.ipynb)
├── src/                # Modularized source code (data, models, utils, train, evaluate)
├── results/            # Trained models, restored outputs, and evaluation plots
├── basicsr/            # Core Restormer / BasicSR framework & DNG dataset loaders
├── Options/            # YAML training & evaluation configurations
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

## 3. Dataset(s) Used

- **Real Paired & Unpaired RAW DNG Captures (Sigma fp):** Linear 14-bit Bayer RAW `.DNG` sequences captured under flickering artificial lighting alongside clean reference frames.
- **Physically Realistic Synthetic Banding:** On-the-fly multiplicative rolling-shutter modulation $I_{\text{banded}}(x, y) = I_{\text{clean}}(x, y) \cdot M(y)$ generated from clean DNGs via `synthetic_banding.py`.
- Large `.DNG` datasets are hosted externally (see [data/README.md](data/README.md) for directory layout and pairing instructions).

## 4. Model & Method Overview

- **4-Channel Unpacked Bayer Representation:** 2D RAW Bayer `(H, W)` is unpacked into `(H/2, W/2, 4)` `[R, Gr, Gb, B]` normalized to `[0, 1]` using camera black/white levels (`black_level=1024`, `white_level=16383`).
- **Restormer Architecture:** 4-level U-Net Transformer with Multi-Dconv Head Transposed Attention (MDTA) and Gated-Dconv Feed-Forward Network (GDFN) adapted for 4-channel RAW input/output (`basicsr/models/archs/restormer_arch.py`).
- **Directional Readout & Full-Frame Tiling:** Sensor readout rows are aligned along axis 0 before inference; full-frame reconstruction uses vertical strip processing with smooth-step/Hann overlap cross-fading (`boosted_debanding_pipeline.py`).
- **Directional Banding FFT Loss:** Targets periodic horizontal scanline harmonics in frequency space alongside spatial reconstruction loss.

For full technical details, see [README_DEBANDING.md](README_DEBANDING.md) and [PROJECT.md](PROJECT.md).

## 5. Instructions to Run the Code

### Environment Setup
```bash
pip install -r requirements.txt
python setup.py develop --no_cuda_ext
```

### Quick Verification
```bash
python smoke_test.py
```

### Training (with Reproducible Seed)
```bash
python -m src.train -opt Options/Debanding_Restormer_RAW_Stage3b_Extended.yml --seed 42
```

### Evaluation & Inference
```bash
python -m src.evaluate --seed 42
```
Or explore interactively in `notebooks/debanding_demo.ipynb`.

## 6. Summary of Results & Key Findings

- **Linear RAW Domain Advantage:** Restoring in linear Bayer space before ISP demosaicing avoids non-linear gamma/tone-mapping distortion and color aliasing, keeping the banding modulation strictly linear and multiplicative.
- **Harmonic Suppression:** The pipeline suppresses primary rolling-shutter FFT harmonic peaks (>10 dB reduction) while maintaining low pixel-level distortion on non-banded regions.
- **Full-Frame Consistency:** Smooth-step/Hann overlap blending eliminates per-strip DC offset seams and preserves global exposure across full-resolution DNG frames.

---

*Built upon [Restormer: Efficient Transformer for High-Resolution Image Restoration (CVPR 2022)](https://github.com/swz30/Restormer).*
