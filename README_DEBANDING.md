# Restormer RAW DNG Debanding Guide

Comprehensive guide for training, data preparation, loss configuration, and architectural modifications for Electronic Rolling Shutter (ERS) debanding on Bayer RAW DNG images using Restormer.

---

## Table of Contents
1. [Overview & Architecture](#1-overview--architecture)
2. [Dataset Directory Setup & Placement](#2-dataset-directory-setup--placement)
3. [Training Modes & Configurations](#3-training-modes--configurations)
4. [Step-by-Step Training Instructions](#4-step-by-step-training-instructions)
5. [Key Modifications & Design Principles](#5-key-modifications--design-principles)
   - [4-Channel Unpacked Bayer CFA Representation](#4-channel-unpacked-bayer-cfa-representation)
   - [8:1 Vertical Aspect Ratio Patching](#81-vertical-aspect-ratio-patching)
   - [Directional Banding FFT Loss](#directional-banding-fft-loss)
   - [Augmentation Rules (No 90°/270° Rotations, No MixUp)](#augmentation-rules)
   - [VRAM & Memory Optimizations (AMP, Checkpointing, Accumulation)](#vram--memory-optimizations)
6. [Utilities & Helper Tools](#6-utilities--helper-tools)
7. [Testing & Verification](#7-testing--verification)
8. [Troubleshooting & Best Practices](#8-troubleshooting--best-practices)

---

## 1. Overview & Architecture

### The Problem: Electronic Rolling Shutter (ERS) Banding
Under periodic artificial illumination (e.g., 50/60 Hz AC mains producing 100/120 Hz flicker, or high-frequency PWM dimming in LED fixtures), CMOS sensors with electronic rolling shutters expose rows at sequential time offsets. This temporal variation manifests as severe **horizontal luminance and chromatic scanline banding** across the image frame.

```
Time / Sensor Row
  Row 0   -----------------  [ Light Peak   --> Bright Band ]
  Row 50  -----------------  [ Light Trough --> Dark Band   ]
  Row 100 -----------------  [ Light Peak   --> Bright Band ]
```

### Why RAW Bayer Domain?
Standard sRGB restoration suffers because the camera's Image Signal Processor (ISP) applies non-linear operations (gamma correction, local tone mapping, white balancing, and demosaicing) that distort the harmonic structure of the banding.

By restoring in **linear RAW sensor space** before demosaicing:
- Light modulation remains strictly **linear and multiplicative**: $I_{\text{banded}}(x, y) = I_{\text{clean}}(x, y) \cdot M(y)$.
- No color aliasing or demosaicing crosstalk artifacts are baked in.
- The dynamic range and sensor pedestal (Black/White levels) are preserved.

### Restormer Architecture in RAW
The modified Restormer accepts **4 channels** (unpacked Bayer RGGB/BGGR/GRBG/GBRG) and predicts **4 restored Bayer channels**:
```
Input: 2D RAW Bayer (H, W) ──► Unpack ──► (H/2, W/2, 4) [R, Gr, Gb, B] ──► Restormer ──► (H/2, W/2, 4) ──► Pack ──► Restored 2D Bayer
```

---

## 2. Dataset Directory Setup & Placement

Training and validation DNG files should be placed under the `Datasets/` directory.

### Directory Tree
```
Datasets/
├── train/
│   └── DNG/
│       ├── unpaired_clean/       <-- [MODE 1: Synthetic] Place unpaired clean RAW DNGs here
│       └── paired/
│           ├── clean/            <-- [MODES 2 & 3: Paired / Mixed] Clean Ground-Truth DNGs
│           └── banded/           <-- [MODES 2 & 3: Paired / Mixed] Banded Low-Quality DNGs
└── val/
    └── DNG/
        ├── clean/                <-- Validation clean RAW DNGs
        └── banded/               <-- Validation banded RAW DNGs (or leave empty for synthetic val)
```

### File Naming Conventions for Paired Training
When using `paired/clean/` and `paired/banded/`, the dataset loader (`Dataset_DNG_Paired`) matches files using either scheme:

1. **Identical Basenames (Recommended)**:
   - `clean/DSC00123.dng` $\longleftrightarrow$ `banded/DSC00123.dng`
   - `clean/frame_0001.DNG` $\longleftrightarrow$ `banded/frame_0001.DNG`

2. **Common Suffix Stripping**:
   The loader automatically strips common suffixes (`_clean`, `_gt`, `_target`, `_banded`, `_lq`, `_input`, `-clean`, `-banded`):
   - `clean/scene01_clean.dng` $\longleftrightarrow$ `banded/scene01_banded.dng`
   - `clean/IMG_2048_gt.dng` $\longleftrightarrow$ `banded/IMG_2048_lq.dng`

> [!TIP]
> **Automatic Fallback**: If an image in `clean/` does not have a corresponding banded file in `banded/`, the dataset loader does not fail. It automatically falls back to generating on-the-fly physically realistic synthetic banding for that file.

### Automated Sequence Pairing Utility (`pair_image_sequences.py`)
When capturing bracketed sequence shots (1 clean long-exposure / low f-stop photo followed by multiple banded short-exposure photos):
```bash
# Preview sequence groupings and planned 1:1 clean duplicates
python pair_image_sequences.py --dry-run -d Datasets/train/DNG/paired

# Execute pairing (copies clean photos to match banded basenames)
python pair_image_sequences.py -d Datasets/train/DNG/paired

# Instant duplication without extra disk usage via hardlinks:
python pair_image_sequences.py -d Datasets/train/DNG/paired --method hardlink
```
The utility uses f-stop, exposure time, and sequential numbering to map clean references to their banded counterparts, duplicating each clean image with the banded file's basename into `clean/`, and moving the single reference originals safely into `clean/originals/`.

---

## 3. Training Modes & Configurations

Three tailored configuration files are located in `Options/`:

| Training Mode | Config File | Clean Data Path | Banded Data Path | Description |
| :--- | :--- | :--- | :--- | :--- |
| **1. Pure Synthetic** | `Options/Debanding_Restormer_RAW_Synthetic.yml` | `Datasets/train/DNG/unpaired_clean` | `~` (None) | Requires only clean DNGs. Injects randomized sine, square, PWM, and chromatic banding on-the-fly every iteration (infinite variation, zero disk storage for LQ). |
| **2. Pure Paired** | `Options/Debanding_Restormer_RAW_Paired.yml` | `Datasets/train/DNG/paired/clean` | `Datasets/train/DNG/paired/banded` | Uses paired real or pre-generated banded/clean DNG files from disk. |
| **3. Mixed Training** | `Options/Debanding_Restormer_RAW_Mixed.yml` | `Datasets/train/DNG/paired/clean` | `Datasets/train/DNG/paired/banded` | Blends real paired files and on-the-fly synthetic banding (`synthetic_ratio: 0.5` = 50% paired, 50% synthetic). |

---

## 4. Step-by-Step Training Instructions

### Environment Setup
Activate your conda or virtual environment with PyTorch and dependencies installed:
```bash
conda activate restormer
```
Verify the installation and GPU availability:
```bash
python smoke_test.py
```

### Launching Training

#### Single-GPU / WSL2 Workstation (Recommended for local development)
```bash
# Mode 1: Pure Synthetic (Clean images only)
python basicsr/train.py -opt Options/Debanding_Restormer_RAW_Synthetic.yml

# Mode 2: Pure Paired
python basicsr/train.py -opt Options/Debanding_Restormer_RAW_Paired.yml

# Mode 3: Mixed (50% paired disk files + 50% on-the-fly synthetic)
python basicsr/train.py -opt Options/Debanding_Restormer_RAW_Mixed.yml
```

#### Multi-GPU Distributed Training
To run with distributed data parallel on multiple GPUs (e.g., 2, 4, or 8 GPUs):
```bash
# Using PyTorch distributed launcher on 4 GPUs
python -m torch.distributed.launch --nproc_per_node=4 --master_port=4321 \
    basicsr/train.py -opt Options/Debanding_Restormer_RAW_Mixed.yml --launcher pytorch

# Or using torchrun
torchrun --nproc_per_node=4 \
    basicsr/train.py -opt Options/Debanding_Restormer_RAW_Mixed.yml --launcher pytorch
```

### Resuming Training from Checkpoint
To resume an interrupted run, edit the `path` section of your configuration YAML:
```yaml
path:
  pretrain_network_g: ~
  strict_load_g: true
  resume_state: experiments/Debanding_Restormer_RAW_Mixed/training_states/120000.state
```
Then run the training command as usual.

### Monitoring Logs & TensorBoard
TensorBoard event files are saved automatically in `experiments/<name>/tb_logger/`:
```bash
tensorboard --logdir experiments/
```

---

## 5. Key Modifications & Design Principles

### 4-Channel Unpacked Bayer CFA Representation
Unlike 3-channel RGB networks, the raw sensor mosaic is unpacked into 4 distinct sub-channels:
- RGGB pattern: `R = cfa[0::2, 0::2]`, `Gr = cfa[0::2, 1::2]`, `Gb = cfa[1::2, 0::2]`, `B = cfa[1::2, 1::2]`
- Network dimensions:
  ```yaml
  network_g:
    type: Restormer
    inp_channels: 4     # R, Gr, Gb, B
    out_channels: 4     # Restored R, Gr, Gb, B
  ```

### 8:1 Vertical Aspect Ratio Patching
Standard restoration networks train on square patches (e.g. $128 \times 128$). For horizontal rolling shutter debanding, square patches waste horizontal dimensions and fail to capture enough vertical cycles of low-frequency flicker.

We enforce an **8:1 vertical aspect ratio**:
- In unpacked 4-channel space: `gt_size: [256, 32]` ($H=256, W=32$).
- In full 2D Bayer mosaic space: corresponds to $512 \times 64$.
- **Why this matters**:
  - Captures 4 to 16 full oscillation cycles vertically.
  - Keeps width narrow ($W=32$), reducing self-attention token count and saving massive GPU VRAM.

```
       W=32
      ┌────┐
      │    │  ▲
      │ ~  │  │
      │ ~  │  │
      │ ~  │  │  H=256 (Captures multiple horizontal scanline periods)
      │ ~  │  │
      │ ~  │  │
      │    │  ▼
      └────┘
```

### Directional Banding FFT Loss
Traditional spatial losses ($L_1$ / Charbonnier) can get stuck removing fine noise while ignoring faint periodic scanline hum. 

We use `BandingFFTLoss` (`basicsr/models/losses/losses.py`), combining:
1. **1D Horizontal Scanline Projection FFT**:
   Rows are averaged across horizontal width (`torch.mean(pred, dim=-1)`), collapsing spatial image texture into a 1D vertical profile where horizontal banding becomes dominant sinusoidal spikes. The 1D FFT penalizes these harmonic peaks.
2. **2D Spectral FFT**:
   Enforces general 2D frequency-domain sharpness and prevents over-smoothing.

```yaml
train:
  pixel_opt:
    type: L1Loss
    loss_weight: 1.0
  fft_opt:
    type: BandingFFTLoss
    loss_weight: 0.1
    loss_weight_1d: 1.0   # Strong penalty for horizontal scanline harmonics
    loss_weight_2d: 0.5   # 2D spectral fidelity
    criterion: l1
```

### Augmentation Rules

#### 1. Forbidden Rotations (`allow_rotation: false`)
- Standard pipelines apply random 90° and 270° rotations.
- **For debanding, this is strictly prohibited**:
  - 90° rotation transforms horizontal scanlines into vertical lines, which destroys the directional prior.
  - 90° rotation swaps $H$ and $W$, breaking the 8:1 vertical patch geometry.
- Horizontal flips (`np.fliplr`) and vertical flips (`np.flipud`) are safe and fully enabled.

#### 2. Disabled MixUp (`mixup: false`)
- MixUp blends two images linearly. Blending two different images with different banding frequencies or phase shifts creates unnatural beat frequencies and interference patterns that confuse the network.
- `mixing_augs: mixup: false` is configured across all debanding configs.

### VRAM & Memory Optimizations

The debanding pipeline includes three optimizations enabling training on consumer GPUs (e.g. 8GB-12GB VRAM):

1. **Gradient Checkpointing** (`use_checkpoint: true`):
   Recomputes activations during backward pass for transformer blocks, saving $\sim 65\%$ activation VRAM:
   ```yaml
   network_g:
     use_checkpoint: true
   ```
2. **Automatic Mixed Precision (AMP)** (`use_amp: true`):
   Uses PyTorch FP16 `torch.amp.autocast('cuda')` with `GradScaler` for $2\times$ training speedup and $50\%$ memory savings.
3. **Gradient Accumulation** (`accum_iters: 2`):
   Physical batch size of 4 with 2 accumulation steps yields an effective batch size of 8 without extra VRAM.
4. **Worker Cap for WSL2** (`num_worker_per_gpu: 4`):
   Prevents `/dev/shm` shared memory exhaustion and bus errors in WSL2 environments.

---

## 6. Utilities & Helper Tools

### 1. Generating Paired / Synthetic DNG Datasets
Use `generate_debanding_dataset.py` to pre-generate paired clean and banded DNG files:
```bash
# Generate banded counterparts from an existing folder of clean DNGs:
python generate_debanding_dataset.py \
    --input_dir ./Datasets/my_clean_dngs/ \
    --output_dir ./Datasets/train/DNG/paired/

# If no input DNGs exist, generate 20 synthetic clean DNGs and banded pairs:
python generate_debanding_dataset.py \
    --output_dir ./Datasets/train/DNG/paired/ \
    --num_samples 20
```

### 2. Interactive Synthetic Banding & Preview CLI
Use `demo_dng_banding.py` to simulate different lighting conditions and preview debanding artifacts:
```bash
# Simulate 100 Hz fluorescent lighting with 1/1000s shutter:
python demo_dng_banding.py \
    --light_freq 100.0 \
    --shutter_speed 0.001 \
    --preview ./results/fluorescent_preview.png

# Simulate PWM LED flicker with green-magenta chromatic shift:
python demo_dng_banding.py \
    --waveform square \
    --frequency 14.0 \
    --amplitude 0.35 \
    --duty_cycle 0.6 \
    --chromatic \
    --preview ./results/pwm_chromatic_preview.png
```

### 3. Automated Sigma fp / fp L USB-C Capture Utility (`sigma_fp_capture.py`)
To automatically capture real-world paired training sets under stage PWM lighting:
```bash
# Preview and test exposure pair planning (Dry Run)
python sigma_fp_capture.py --output-dir Datasets/train/DNG/paired --pairs 10 --dry-run

# Live capture 30 pairs on tripod under stage PWM lighting
python sigma_fp_capture.py --output-dir Datasets/train/DNG/paired --pairs 30

# Dim stage setup: base ISO 400 with interactive repositioning between pairs
python sigma_fp_capture.py --output-dir Datasets/train/DNG/paired --base-iso 400 --interactive --pairs 20
```

---

## 7. Testing & Verification

Unit tests are included to verify model forward passes, Bayer packing/unpacking, and frequency-domain losses:

```bash
# 1. Test BandingFFTLoss and standard FFTLoss forward and backward passes
python -m unittest tests/test_debanding_loss.py

# 2. Test basic Restormer model instantiation and CUDA forward pass
python smoke_test.py
```

---

## 8. Troubleshooting & Best Practices

| Issue | Cause | Solution |
| :--- | :--- | :--- |
| **CUDA Out of Memory (OOM)** | Large batch size or patch size | Ensure `use_checkpoint: true` and `use_amp: true` are enabled in YAML. Reduce `batch_size_per_gpu` from 4 to 2 and increase `accum_iters` to 4. |
| **WSL2 DataLoader Bus Error (`/dev/shm`)** | Insufficient shared memory in WSL2 | Ensure `num_worker_per_gpu` is set to $\le 4$. You can also increase WSL2 swap/shm in `%USERPROFILE%\.wslconfig`. |
| **Odd Dimensions in RAW DNG** | Sensor resolution has odd width/height | `dng_dataset.py` automatically crops odd pixel boundaries to even numbers before 4-channel unpacking. |
| **Incorrect Color / Black Level Cast** | Custom sensor with unusual black level | Verify the DNG has standard TIFF tag `50714` (BlackLevel). `read_dng_linear()` falls back to `512.0` if tag is missing. |
| **Empty Validation Dataset Error** | No DNG files in `Datasets/val/DNG/clean` | Place at least 1-2 validation DNGs in `Datasets/val/DNG/clean/`, or use `generate_debanding_dataset.py` to create synthetic validation samples. |

---

## Summary of File Roles

- [Options/Debanding_Restormer_RAW_Synthetic.yml](file:///home/joy/projects/Restormer/Options/Debanding_Restormer_RAW_Synthetic.yml): Pure on-the-fly synthetic training config.
- [Options/Debanding_Restormer_RAW_Paired.yml](file:///home/joy/projects/Restormer/Options/Debanding_Restormer_RAW_Paired.yml): Pure paired disk file training config.
- [Options/Debanding_Restormer_RAW_Mixed.yml](file:///home/joy/projects/Restormer/Options/Debanding_Restormer_RAW_Mixed.yml): 50/50 mixed disk + synthetic training config.
- [basicsr/data/dng_dataset.py](file:///home/joy/projects/Restormer/basicsr/data/dng_dataset.py): DNG loader, Bayer unpacker, 8:1 aspect ratio patcher, and synthetic injector.
- [basicsr/models/losses/losses.py](file:///home/joy/projects/Restormer/basicsr/models/losses/losses.py): `BandingFFTLoss` (1D scanline projection + 2D spectral FFT).
- [basicsr/models/archs/restormer_arch.py](file:///home/joy/projects/Restormer/basicsr/models/archs/restormer_arch.py): 4-channel Restormer with gradient checkpointing.
- [generate_debanding_dataset.py](file:///home/joy/projects/Restormer/generate_debanding_dataset.py): Utility to create paired clean/banded datasets.
- [demo_dng_banding.py](file:///home/joy/projects/Restormer/demo_dng_banding.py): CLI demo to apply and preview synthetic rolling shutter banding.
- [tests/test_debanding_loss.py](file:///home/joy/projects/Restormer/tests/test_debanding_loss.py): Unit tests for directional banding losses.
