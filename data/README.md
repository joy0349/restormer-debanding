# Dataset Directory (`/data`)

This directory is reserved for small sample data files and dataset download/preparation instructions. Large RAW DNG datasets are **not** tracked directly in Git.

## Expected Directory Structure

```text
data/
├── README.md
└── DNG/
    ├── train/
    │   ├── unpaired_clean/   # Clean RAW DNGs for synthetic banding generation
    │   └── paired/
    │       ├── clean/        # Ground-truth clean RAW DNGs
    │       └── banded/       # Corresponding rolling-shutter banded RAW DNGs
    └── val/
        ├── clean/            # Validation clean RAW DNGs
        └── banded/           # Validation banded RAW DNGs
```

## Accessing the Full Dataset

- **Large RAW DNG Datasets**: Hosted externally (Google Drive / Box). Place downloaded `.DNG` files into `data/DNG/train/` and `data/DNG/val/` (or `Datasets/` as configured in `Options/*.yml`).
- **Bracketed Sequence Pairing**: Use `pair_image_sequences.py` to automatically match clean reference frames to banded captures:
  ```bash
  python pair_image_sequences.py --dry-run -d data/DNG/train/paired
  python pair_image_sequences.py -d data/DNG/train/paired
  ```
- **Synthetic Banding Generation**: Use `src/data/synthetic_banding.py` (or `synthetic_banding.py`) to generate physically realistic rolling-shutter banding on-the-fly from clean DNGs.
