"""
Demonstration and CLI tool for applying synthetic rolling shutter banding to DNG RAW files.

Examples:
    # 1. Generate synthetic DNG and apply sine-wave banding
    python demo_dng_banding.py --waveform sine --frequency 8.0 --amplitude 0.25 --preview ./results/sine_preview.png

    # 2. Apply PWM square-wave banding with 60% duty cycle
    python demo_dng_banding.py --waveform square --frequency 12.0 --amplitude 0.35 --duty_cycle 0.6 --preview ./results/square_preview.png

    # 3. Apply banding from physical parameters (e.g. 100Hz mains flicker, 1/1000s shutter speed)
    python demo_dng_banding.py --light_freq 100.0 --shutter_speed 0.001 --preview ./results/physical_preview.png
"""

import argparse
import os
import numpy as np
import tifffile
from PIL import Image

from synthetic_banding import (
    BandingConfig,
    apply_banding_to_dng,
    create_synthetic_dng,
    get_cfa_channel_mask
)


def simple_demosaic_rggb(raw_array: np.ndarray, black_level: float = 512.0, white_level: float = 16383.0) -> np.ndarray:
    """Fast linear demosaicing and sRGB gamma mapping for preview visualization.

    Converts a 2D RGGB Bayer array into a displayable 8-bit (H/2, W/2, 3) RGB image.
    """
    raw_linear = np.maximum(raw_array.astype(np.float64) - black_level, 0.0)
    raw_linear /= max(white_level - black_level, 1.0)

    # Downsample 2x2 Bayer blocks to RGB
    r = raw_linear[0::2, 0::2]
    gr = raw_linear[0::2, 1::2]
    gb = raw_linear[1::2, 0::2]
    b = raw_linear[1::2, 1::2]
    g = 0.5 * (gr + gb)

    # Basic camera white balance gains (approx daylight: R: 1.8, G: 1.0, B: 1.5)
    rgb = np.stack([r * 1.8, g * 1.0, b * 1.5], axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0)

    # Apply standard sRGB gamma 2.2 approximation
    rgb_gamma = np.power(rgb, 1.0 / 2.2)
    return (rgb_gamma * 255.0).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Apply synthetic rolling shutter banding to DNG raw files.")
    parser.add_argument("--input", type=str, default=None, help="Input .dng file path. If omitted, a synthetic DNG is generated.")
    parser.add_argument("--output", type=str, default="./results/banded_output.dng", help="Output .dng file path.")
    parser.add_argument("--preview", type=str, default="./results/banding_comparison.png", help="Path to save preview image comparison.")
    parser.add_argument("--waveform", type=str, default="sine", choices=["sine", "square", "smoothed_square", "triangle", "sawtooth"], help="Banding waveform type.")
    parser.add_argument("--frequency", type=float, default=8.0, help="Spatial frequency in cycles per frame.")
    parser.add_argument("--amplitude", type=float, default=0.25, help="Modulation amplitude in [0.0, 1.0).")
    parser.add_argument("--shift", type=float, default=0.0, help="Phase shift in radians.")
    parser.add_argument("--duty_cycle", type=float, default=0.5, help="Duty cycle for square waves (0.0 to 1.0).")
    parser.add_argument("--orientation", type=str, default="horizontal", choices=["horizontal", "vertical"], help="Scanline direction.")
    parser.add_argument("--chromatic", action="store_true", help="Enable chromatic Bayer flicker (green-magenta shift).")

    # Optional physical parameters
    parser.add_argument("--light_freq", type=float, default=None, help="Artificial light flicker frequency in Hz (e.g. 100, 120, or 1000).")
    parser.add_argument("--shutter_speed", type=float, default=1.0 / 1000.0, help="Camera shutter speed in seconds (e.g. 0.001).")
    parser.add_argument("--readout_time", type=float, default=1.0 / 30.0, help="Sensor rolling shutter readout time in seconds (e.g. 0.033).")

    args = parser.parse_args()

    # Determine BandingConfig
    if args.light_freq is not None:
        print(f"Using physical parameterization: Light={args.light_freq}Hz, Shutter={args.shutter_speed}s, Readout={args.readout_time}s")
        config = BandingConfig.from_physical_parameters(
            light_frequency_hz=args.light_freq,
            shutter_speed_s=args.shutter_speed,
            sensor_readout_time_s=args.readout_time,
            waveform=args.waveform,
            base_amplitude=args.amplitude,
            initial_phase=args.shift,
            duty_cycle=args.duty_cycle,
            orientation=args.orientation
        )
    else:
        amp = (args.amplitude * 1.2, args.amplitude * 0.8, args.amplitude * 0.8, args.amplitude * 1.2) if args.chromatic else args.amplitude
        chrom_shifts = (0.0, 0.5, 0.5, 0.0) if args.chromatic else None
        config = BandingConfig(
            waveform=args.waveform,
            frequency=args.frequency,
            amplitude=amp,
            shift=args.shift,
            duty_cycle=args.duty_cycle,
            orientation=args.orientation,
            chromatic_shifts=chrom_shifts
        )

    # Input DNG handling
    input_dng = args.input
    if input_dng is None or not os.path.isfile(input_dng):
        synthetic_src = "./results/synthetic_sample.dng"
        print(f"No input DNG provided. Generating synthetic 128x128 test DNG at {synthetic_src}...")
        create_synthetic_dng(synthetic_src, shape=(128, 128), pattern='RGGB', black_level=512, white_level=16383, scene_type='patches')
        input_dng = synthetic_src

    print(f"Applying synthetic rolling shutter banding to: {input_dng}")
    print(f"  Configuration: waveform={config.waveform}, frequency={config.frequency:.2f}, amplitude={config.amplitude}, shift={config.shift:.2f}")

    metadata = apply_banding_to_dng(input_dng, args.output, config)
    print(f"Successfully generated banded DNG: {args.output}")
    print(f"  Image shape: {metadata['shape']}, dtype: {metadata['dtype']}, CFA: {metadata['cfa_pattern']}")

    # Generate preview comparison image if requested
    if args.preview:
        with tifffile.TiffFile(input_dng) as f_in, tifffile.TiffFile(args.output) as f_out:
            raw_clean = f_in.pages[0].asarray()
            raw_banded = f_out.pages[0].asarray()

            bl = metadata['black_level']
            wl = metadata['white_level']
            bl_scalar = float(bl[0]) if isinstance(bl, (tuple, list)) else float(bl)

            rgb_clean = simple_demosaic_rggb(raw_clean, black_level=bl_scalar, white_level=wl)
            rgb_banded = simple_demosaic_rggb(raw_banded, black_level=bl_scalar, white_level=wl)

            # Concatenate horizontally: [Clean | Banded]
            comparison = np.concatenate([rgb_clean, rgb_banded], axis=1)

            os.makedirs(os.path.dirname(os.path.abspath(args.preview)), exist_ok=True)
            Image.fromarray(comparison).save(args.preview)
            print(f"Saved side-by-side preview to: {args.preview}")


if __name__ == "__main__":
    main()
