"""
Synthetic Electronic Rolling Shutter (ERS) Banding Simulation for RAW / DNG Images.

Simulates the spatial-temporal interference between periodic artificial lighting
(AC mains 50/60 Hz incandescent/fluorescent flicker and high-frequency PWM LEDs)
and CMOS electronic rolling shutter row-by-row readout.

Operates in the linear raw sensor domain, respecting sensor black/white level pedestals,
Bayer Color Filter Array (CFA) mosaics, and preserving DNG metadata tags.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, Union, Dict, Any, List
import os
import math
import numpy as np
import tifffile


@dataclass
class BandingConfig:
    """Configuration for synthetic rolling shutter banding.

    Attributes:
        waveform: 'sine', 'square', 'smoothed_square', 'triangle', or 'sawtooth'.
        frequency: Spatial frequency in cycles per frame height (or width if vertical).
        amplitude: Peak modulation amplitude in [0.0, 1.0).
            Can also be a tuple of 4 floats (R, Gr, Gb, B) for chromatic Bayer flicker.
        shift: Phase shift in radians [0, 2*pi] or fraction of a period.
        duty_cycle: Pulse width duty cycle in (0.0, 1.0) for square/PWM waves (default: 0.5).
        orientation: 'horizontal' (row-by-row rolling shutter) or 'vertical' (column-wise).
        smoothing_factor: Roll-off transition smoothness for 'smoothed_square' (default: 0.05).
        chromatic_shifts: Optional tuple of 4 phase offsets (rad) for (R, Gr, Gb, B) channels
            to simulate phosphor decay lag in fluorescent tubes or multi-die LED flicker.
        mode: 'multiplicative' (physically accurate incident light modulation) or 'additive'.
        frequencies: Optional list of frequencies (1, 2, or 3 distinct frequencies) across the frame.
        frequency_weights: Optional relative weights for multiple frequencies.
        frequency_shifts: Optional phase shifts for multiple frequencies.
        min_trough_floor: Minimum non-zero floor for the dark band trough (near, not complete black).
    """
    waveform: str = 'sine'
    frequency: float = 6.0
    amplitude: Union[float, Tuple[float, float, float, float]] = 0.2
    shift: float = 0.0
    duty_cycle: float = 0.5
    orientation: str = 'horizontal'
    smoothing_factor: float = 0.05
    chromatic_shifts: Optional[Tuple[float, float, float, float]] = None
    mode: str = 'multiplicative'
    num_harmonics: int = 1
    harmonic_decay: float = 0.5
    row_noise_sigma: float = 0.0
    gain_dependent: bool = False
    gain_floor: float = 0.3
    frequencies: Optional[List[float]] = None
    frequency_weights: Optional[List[float]] = None
    frequency_shifts: Optional[List[float]] = None
    min_trough_floor: float = 0.03
    preserve_mean: bool = True
    spatial_mask_mode: str = 'full'
    spatial_mask_params: Optional[Dict[str, float]] = None

    @classmethod
    def from_physical_parameters(
        cls,
        light_frequency_hz: float = 100.0,
        shutter_speed_s: float = 1.0 / 1000.0,
        sensor_readout_time_s: float = 1.0 / 30.0,
        waveform: str = 'sine',
        base_amplitude: float = 0.3,
        initial_phase: float = 0.0,
        duty_cycle: float = 0.5,
        orientation: str = 'horizontal',
        chromatic_shifts: Optional[Tuple[float, float, float, float]] = None
    ) -> 'BandingConfig':
        """Construct a BandingConfig from camera exposure and lighting parameters.

        Args:
            light_frequency_hz: Flicker frequency (e.g. 100Hz for 50Hz mains, 120Hz for 60Hz mains,
                or 500-2000Hz for PWM LEDs).
            shutter_speed_s: Camera exposure time per row in seconds (e.g. 1/500, 1/1000, 1/2000).
            sensor_readout_time_s: Total rolling shutter readout time for the sensor frame in seconds.
            waveform: 'sine', 'square', or 'smoothed_square'.
            base_amplitude: Peak light intensity modulation depth at infinitesimal exposure.
            initial_phase: Initial lighting phase offset at top scanline in radians.
            duty_cycle: PWM duty cycle for square waves.
            orientation: Readout orientation ('horizontal' or 'vertical').
            chromatic_shifts: Optional per-channel phase shifts.

        Returns:
            BandingConfig with physically computed spatial frequency and sinc-attenuated amplitude.
        """
        # Spatial frequency: cycles per frame = f_light * t_readout
        spatial_frequency = float(light_frequency_hz * sensor_readout_time_s)

        # Finite exposure integration acts as a box filter of duration shutter_speed_s.
        # Fourier transform of a box filter of length T is sinc(pi * f * T).
        arg = math.pi * light_frequency_hz * shutter_speed_s
        sinc_attenuation = abs(math.sin(arg) / arg) if arg != 0 else 1.0

        effective_amplitude = float(base_amplitude * sinc_attenuation)

        return cls(
            waveform=waveform,
            frequency=spatial_frequency,
            amplitude=effective_amplitude,
            shift=initial_phase,
            duty_cycle=duty_cycle,
            orientation=orientation,
            chromatic_shifts=chromatic_shifts,
            mode='multiplicative'
        )


def generate_banding_profile(
    length: int,
    config: BandingConfig,
    channel_idx: Optional[int] = None
) -> np.ndarray:
    """Generate a 1-D banding modulation profile across scanlines.

    Args:
        length: Number of pixels along the readout axis (rows for horizontal, cols for vertical).
        config: BandingConfig specifying frequency, amplitude, wave type, and shift.
        channel_idx: Bayer channel index (0=R, 1=Gr, 2=Gb, 3=B) for channel-specific modulation.

    Returns:
        1D float64 array of length `length` representing the modulation factor at each line.
    """
    # Determine channel-specific amplitude
    if isinstance(config.amplitude, (tuple, list)):
        amp = float(config.amplitude[channel_idx % len(config.amplitude)]) if channel_idx is not None else float(np.mean(config.amplitude))
    else:
        amp = float(config.amplitude)

    if amp <= 1e-8:
        if config.mode == 'multiplicative':
            return np.ones(length, dtype=np.float64)
        return np.zeros(length, dtype=np.float64)

    # Determine channel-specific phase shift
    phase = float(config.shift)
    if config.chromatic_shifts is not None and channel_idx is not None:
        phase += float(config.chromatic_shifts[channel_idx % len(config.chromatic_shifts)])

    # Normalized spatial coordinate y in [0, 1) - frequency remains strictly constant across y
    y = np.linspace(0.0, 1.0, length, endpoint=False, dtype=np.float64)
    wf = config.waveform.lower()

    def _eval_waveform(theta_arr: np.ndarray, wave_type: str, duty: float, smooth: float) -> np.ndarray:
        if wave_type == 'sine':
            return np.sin(theta_arr)
        elif wave_type == 'square':
            threshold = math.cos(math.pi * duty)
            return np.where(np.sin(theta_arr) >= threshold, 1.0, -1.0)
        elif wave_type in ('smoothed_square', 'soft_square'):
            threshold = math.cos(math.pi * duty)
            k = 1.0 / max(float(smooth), 1e-4)
            return np.tanh(k * (np.sin(theta_arr) - threshold))
        elif wave_type == 'triangle':
            norm_phase = (theta_arr / (2.0 * math.pi)) % 1.0
            return 2.0 * np.abs(2.0 * (norm_phase - np.floor(norm_phase + 0.5))) - 1.0
        elif wave_type == 'sawtooth':
            norm_phase = (theta_arr / (2.0 * math.pi)) % 1.0
            return 2.0 * (norm_phase - 0.5)
        else:
            return np.sin(theta_arr)

    # Multi-frequency support: 1 constant frequency for most samples, 2-3 rarely
    if config.frequencies is not None and len(config.frequencies) > 0:
        freq_list = [float(f) for f in config.frequencies]
        weights = [float(w) for w in (config.frequency_weights if config.frequency_weights is not None else [1.0] * len(freq_list))]
        shifts = [float(s) for s in (config.frequency_shifts if config.frequency_shifts is not None else [phase] * len(freq_list))]
    else:
        freq_list = [float(config.frequency)]
        weights = [1.0]
        shifts = [phase]

    total_weight = sum(weights)
    wave = np.zeros(length, dtype=np.float64)
    for f, s, w in zip(freq_list, shifts, weights):
        theta = 2.0 * math.pi * f * y + s
        sub_wave = _eval_waveform(theta, wf, config.duty_cycle, config.smoothing_factor)
        if getattr(config, 'preserve_mean', True) and f >= 1.0:
            sub_wave = sub_wave - np.mean(sub_wave)
            peak = np.max(np.abs(sub_wave))
            if peak > 1e-6:
                sub_wave = sub_wave / peak
        # Optional harmonics on primary frequency
        if config.num_harmonics > 1 and len(freq_list) == 1:
            harmonic_sum = 1.0
            for n in range(2, int(config.num_harmonics) + 1):
                h_decay = float(config.harmonic_decay) ** (n - 1)
                h_theta = 2.0 * math.pi * (f * n) * y + (s * n)
                h_wave = _eval_waveform(h_theta, wf, config.duty_cycle, config.smoothing_factor)
                sub_wave = sub_wave + h_decay * h_wave
                harmonic_sum += h_decay
            sub_wave = sub_wave / harmonic_sum
        wave += w * sub_wave

    wave = wave / max(total_weight, 1e-6)
    if getattr(config, 'preserve_mean', True):
        wave = wave - np.mean(wave)

    # Add row-correlated noise floor
    if config.row_noise_sigma > 0:
        row_noise = np.random.normal(0, float(config.row_noise_sigma), size=length)
        wave = wave + row_noise

    if config.mode == 'multiplicative':
        # w(y) = 1.0 + amp * wave(theta)
        profile = 1.0 + amp * wave
        # Ensure dark band cycle has non-zero floor: near, but strictly not complete black
        floor = max(float(getattr(config, 'min_trough_floor', 0.03)), 0.01)
        profile = np.clip(profile, floor, None)
        if getattr(config, 'preserve_mean', True):
            mean_prof = float(np.mean(profile))
            if mean_prof > 1e-6:
                profile = profile / mean_prof
    elif config.mode == 'additive':
        profile = amp * wave
    else:
        raise ValueError(f"Unsupported mode '{config.mode}'. Choose 'multiplicative' or 'additive'.")

    return profile


def generate_2d_illumination_mask(
    shape: Tuple[int, int],
    config: BandingConfig,
    linear_signal: Optional[np.ndarray] = None
) -> np.ndarray:
    """Generate a smooth 2D spatial illumination mask in [0, 1] for localized flickering light sources.

    Modes:
    - 'full': Uniform 1.0 across entire frame.
    - 'horizontal_gradient': Smooth transition across width (e.g. window/lamp on one side).
    - 'gaussian_spot': 2D elliptical spotlight illuminating part of the subject/background.
    - 'luma_keyed': Banding weighted toward brighter illuminated surfaces vs ambient shadows.
    """
    h, w = shape[:2]
    mode = getattr(config, 'spatial_mask_mode', 'full')
    if not mode or mode == 'full':
        return np.ones((h, w), dtype=np.float64)

    params = config.spatial_mask_params or {}
    y = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, np.newaxis]
    x = np.linspace(0.0, 1.0, w, dtype=np.float64)[np.newaxis, :]

    if mode == 'horizontal_gradient':
        x0 = float(params.get('x0', 0.5))
        sharpness = float(params.get('sharpness', 8.0))
        invert = bool(params.get('invert', False))
        mask = 1.0 / (1.0 + np.exp(-sharpness * (x - x0)))
        if invert:
            mask = 1.0 - mask
        return np.broadcast_to(mask, (h, w)).copy()

    elif mode == 'gaussian_spot':
        cx = float(params.get('cx', 0.5))
        cy = float(params.get('cy', 0.5))
        sigma_x = max(float(params.get('sigma_x', 0.25)), 0.05)
        sigma_y = max(float(params.get('sigma_y', 0.35)), 0.05)
        dist_sq = ((x - cx) / sigma_x) ** 2 + ((y - cy) / sigma_y) ** 2
        mask = np.exp(-0.5 * dist_sq)
        return np.clip(mask, 0.0, 1.0)

    elif mode == 'luma_keyed' and linear_signal is not None:
        sig_2d = linear_signal if linear_signal.ndim == 2 else np.mean(linear_signal, axis=-1)
        p10 = float(np.percentile(sig_2d, 10))
        p90 = max(float(np.percentile(sig_2d, 90)), p10 + 1e-4)
        mask = np.clip((sig_2d - p10) / (p90 - p10), 0.0, 1.0)
        if bool(params.get('invert', False)):
            mask = 1.0 - mask
        return mask.astype(np.float64)

    return np.ones((h, w), dtype=np.float64)


def get_cfa_channel_mask(shape: Tuple[int, int], pattern: str = 'RGGB') -> Dict[int, np.ndarray]:
    """Generate 2D boolean masks for each Bayer channel (0=R, 1=Gr, 2=Gb, 3=B).

    Args:
        shape: (height, width) of the 2D raw CFA array.
        pattern: Bayer CFA pattern string ('RGGB', 'BGGR', 'GRBG', 'GBRG').

    Returns:
        Dict mapping channel index (0..3) to a 2D boolean numpy array.
    """
    h, w = shape
    y_idx, x_idx = np.indices((h, w))
    even_y = (y_idx % 2 == 0)
    odd_y = ~even_y
    even_x = (x_idx % 2 == 0)
    odd_x = ~even_x

    pattern = pattern.upper()
    masks = {}

    if pattern == 'RGGB':
        masks[0] = even_y & even_x  # R
        masks[1] = even_y & odd_x   # Gr
        masks[2] = odd_y & even_x   # Gb
        masks[3] = odd_y & odd_x    # B
    elif pattern == 'BGGR':
        masks[3] = even_y & even_x  # B
        masks[2] = even_y & odd_x   # Gb
        masks[1] = odd_y & even_x   # Gr
        masks[0] = odd_y & odd_x    # R
    elif pattern == 'GRBG':
        masks[1] = even_y & even_x  # Gr
        masks[0] = even_y & odd_x   # R
        masks[3] = odd_y & even_x   # B
        masks[2] = odd_y & odd_x    # Gb
    elif pattern == 'GBRG':
        masks[2] = even_y & even_x  # Gb
        masks[3] = even_y & odd_x   # B
        masks[0] = odd_y & even_x   # R
        masks[1] = odd_y & odd_x    # Gr
    else:
        # Default uniform pattern
        masks[0] = np.ones((h, w), dtype=bool)

    return masks


def apply_banding_to_raw(
    raw_array: np.ndarray,
    config: BandingConfig,
    black_level: Union[float, Tuple[float, ...], np.ndarray] = 512.0,
    white_level: float = 16383.0,
    cfa_pattern: str = 'RGGB'
) -> np.ndarray:
    """Apply synthetic rolling shutter banding to a raw CFA or linear image array.

    The operation strictly works in the linear raw sensor domain:
        LinearSignal = Raw - BlackLevel
        ModulatedSignal = LinearSignal * Profile (or LinearSignal + Profile)
        OutputRaw = Clip(ModulatedSignal + BlackLevel, BlackLevel, WhiteLevel)

    Args:
        raw_array: 2D (H, W) CFA mosaic array or 3D (H, W, C) linear raw array.
        config: BandingConfig containing waveform, frequency, amplitude, shift, etc.
        black_level: Sensor black pedestal (scalar or per-channel array).
        white_level: Maximum sensor saturation level (e.g. 16383 for 14-bit or 4095 for 12-bit).
        cfa_pattern: Bayer CFA pattern (e.g. 'RGGB', 'BGGR', 'GRBG', 'GBRG').

    Returns:
        Modulated raw array with identical shape and dtype as raw_array.
    """
    orig_dtype = raw_array.dtype
    raw_float = raw_array.astype(np.float64)

    is_2d = (raw_float.ndim == 2)
    h, w = raw_float.shape[:2]

    # Length along the rolling shutter scan direction
    scan_len = h if config.orientation.lower() == 'horizontal' else w

    # Check if channel-differential modulation is needed
    has_channel_diff = (
        isinstance(config.amplitude, (tuple, list)) or
        config.chromatic_shifts is not None
    )
    spatial_mask = generate_2d_illumination_mask((h, w), config, raw_float)

    if is_2d and has_channel_diff:
        # Bayer mosaic channel-specific banding
        cfa_masks = get_cfa_channel_mask((h, w), pattern=cfa_pattern)
        modulated = np.zeros_like(raw_float)

        # Parse black levels per channel
        if isinstance(black_level, (tuple, list, np.ndarray)) and len(black_level) == 4:
            bl_per_ch = [float(b) for b in black_level]
        else:
            bl_per_ch = [float(black_level)] * 4

        for ch_idx, mask in cfa_masks.items():
            bl = bl_per_ch[ch_idx % 4]
            prof_1d = generate_banding_profile(scan_len, config, channel_idx=ch_idx)
            # Expand profile to 2D
            if config.orientation.lower() == 'horizontal':
                prof_2d = prof_1d[:, np.newaxis]
            else:
                prof_2d = prof_1d[np.newaxis, :]

            # Subtract black level for linear photon signal
            linear_signal = np.maximum(raw_float - bl, 0.0)

            if config.mode == 'multiplicative':
                if config.gain_dependent:
                    norm_signal = np.clip(linear_signal / max(float(white_level - bl), 1.0), 0.0, 1.0)
                    gain_map = float(config.gain_floor) + (1.0 - float(config.gain_floor)) * (1.0 - norm_signal)
                    eff_prof = 1.0 + (prof_2d - 1.0) * gain_map * spatial_mask
                    if getattr(config, 'preserve_mean', True):
                        eff_mean = float(np.mean(eff_prof))
                        eff_prof = eff_prof / max(eff_mean, 1e-6)
                    out_signal = linear_signal * eff_prof + bl
                else:
                    eff_prof = 1.0 + (prof_2d - 1.0) * spatial_mask
                    out_signal = linear_signal * eff_prof + bl
            else:
                out_signal = linear_signal + (prof_2d * spatial_mask) * (white_level - bl) + bl

            modulated[mask] = out_signal[mask]

    else:
        # Uniform modulation across channels
        prof_1d = generate_banding_profile(scan_len, config, channel_idx=None)
        if config.orientation.lower() == 'horizontal':
            prof_2d = prof_1d[:, np.newaxis] if is_2d else prof_1d[:, np.newaxis, np.newaxis]
        else:
            prof_2d = prof_1d[np.newaxis, :] if is_2d else prof_1d[np.newaxis, :, np.newaxis]

        smask = spatial_mask if is_2d else spatial_mask[:, :, np.newaxis]
        bl = float(np.mean(black_level))
        linear_signal = np.maximum(raw_float - bl, 0.0)

        if config.mode == 'multiplicative':
            if config.gain_dependent:
                norm_signal = np.clip(linear_signal / max(float(white_level - bl), 1.0), 0.0, 1.0)
                gain_map = float(config.gain_floor) + (1.0 - float(config.gain_floor)) * (1.0 - norm_signal)
                eff_prof = 1.0 + (prof_2d - 1.0) * gain_map * smask
                if getattr(config, 'preserve_mean', True):
                    eff_mean = float(np.mean(eff_prof))
                    eff_prof = eff_prof / max(eff_mean, 1e-6)
                modulated = linear_signal * eff_prof + bl
            else:
                eff_prof = 1.0 + (prof_2d - 1.0) * smask
                modulated = linear_signal * eff_prof + bl
        else:
            modulated = linear_signal + (prof_2d * smask) * (white_level - bl) + bl

    # Clamp to valid sensor range [0, white_level]
    modulated = np.clip(modulated, 0.0, float(white_level))

    # Cast back to original dtype
    if np.issubdtype(orig_dtype, np.integer):
        return np.round(modulated).astype(orig_dtype)
    return modulated.astype(orig_dtype)


def _decode_cfa_pattern(tag_value: Any) -> str:
    """Decode TIFF CFAPattern tag value into a standard 4-char string ('RGGB', etc.)."""
    if isinstance(tag_value, (tuple, list, np.ndarray, bytes)):
        vals = list(tag_value)
        # Tag values: 0=Red, 1=Green, 2=Blue
        num_to_char = {0: 'R', 1: 'G', 2: 'B'}
        if len(vals) == 4:
            return ''.join(num_to_char.get(v, 'G') for v in vals)
    return 'RGGB'


def apply_banding_to_dng(
    input_dng_path: str,
    output_dng_path: str,
    config: BandingConfig,
    black_level: Optional[Union[float, Tuple[float, ...]]] = None,
    white_level: Optional[float] = None
) -> Dict[str, Any]:
    """Read a DNG RAW file, apply synthetic rolling shutter banding, and write back to DNG.

    Preserves original DNG metadata, tags, and CFA geometry.

    Args:
        input_dng_path: Path to the source .dng file.
        output_dng_path: Path to write the banded .dng file.
        config: BandingConfig defining the synthetic banding wave.
        black_level: Optional override for black level (reads from DNG tag 50714 if None).
        white_level: Optional override for white level (reads from DNG tag 50717 if None).

    Returns:
        Dictionary containing metadata and applied parameters.
    """
    if not os.path.isfile(input_dng_path):
        raise FileNotFoundError(f"Input DNG file not found: {input_dng_path}")

    with tifffile.TiffFile(input_dng_path) as tif:
        # Find raw page (usually first page or subifd with CFA photometric)
        raw_page = tif.pages[0]
        raw_data = raw_page.asarray()

        # Extract tags from raw_page
        tags_dict = {tag.code: tag for tag in raw_page.tags.values()}

        # BlackLevel tag: 50714
        if black_level is None:
            if 50714 in tags_dict:
                bl_val = tags_dict[50714].value
                if isinstance(bl_val, (tuple, list, np.ndarray)):
                    black_level = tuple(float(x) for x in bl_val)
                else:
                    black_level = float(bl_val)
            else:
                black_level = 512.0

        # WhiteLevel tag: 50717
        if white_level is None:
            if 50717 in tags_dict:
                white_level = float(tags_dict[50717].value)
            else:
                white_level = float(np.iinfo(raw_data.dtype).max if np.issubdtype(raw_data.dtype, np.integer) else 16383.0)

        # CFAPattern tag: 33422
        cfa_pattern = 'RGGB'
        if 33422 in tags_dict:
            cfa_pattern = _decode_cfa_pattern(tags_dict[33422].value)

        # Prepare extratags to preserve metadata
        # Exclude standard TIFF geometry/strip/resolution tags handled directly by tifffile
        skip_tags = {
            254, 256, 257, 258, 259, 262, 270, 273, 277, 278, 279,
            282, 283, 284, 296, 305, 322, 323, 324, 325, 330
        }
        extratags = []
        for code, tag in tags_dict.items():
            if code not in skip_tags:
                try:
                    extratags.append(
                        (tag.code, tag.dtype, tag.count, tag.value, False)
                    )
                except Exception:
                    # If any non-critical proprietary tag cannot be packed, skip safely
                    pass

    # Apply rolling shutter banding
    banded_raw = apply_banding_to_raw(
        raw_data,
        config=config,
        black_level=black_level,
        white_level=white_level,
        cfa_pattern=cfa_pattern
    )

    # Ensure output directory exists
    out_dir = os.path.dirname(os.path.abspath(output_dng_path))
    os.makedirs(out_dir, exist_ok=True)

    # Write output DNG file
    tifffile.imwrite(
        output_dng_path,
        banded_raw,
        photometric='cfa',
        extratags=extratags
    )

    return {
        'input_path': input_dng_path,
        'output_path': output_dng_path,
        'shape': raw_data.shape,
        'dtype': str(raw_data.dtype),
        'black_level': black_level,
        'white_level': white_level,
        'cfa_pattern': cfa_pattern,
        'config': config
    }


def create_synthetic_dng(
    output_dng_path: str,
    shape: Tuple[int, int] = (128, 128),
    pattern: str = 'RGGB',
    black_level: float = 512.0,
    white_level: float = 16383.0,
    scene_type: str = 'gradient'
) -> str:
    """Generate a valid synthetic Bayer CFA DNG file for testing and validation.

    Args:
        output_dng_path: Destination path for the new .dng file.
        shape: (height, width) of the sensor array.
        pattern: Bayer pattern ('RGGB', 'BGGR', 'GRBG', 'GBRG').
        black_level: Sensor black level offset.
        white_level: Sensor saturation level.
        scene_type: 'gradient', 'patches', or 'uniform'.

    Returns:
        Absolute path to the created DNG file.
    """
    h, w = shape
    if scene_type == 'gradient':
        # Smooth 2D diagonal illumination gradient
        y = np.linspace(0.1, 0.8, h, dtype=np.float64)[:, np.newaxis]
        x = np.linspace(0.1, 0.8, w, dtype=np.float64)[np.newaxis, :]
        linear = (y * 0.5 + x * 0.5) * (white_level - black_level)
    elif scene_type == 'patches':
        # Grid of test patches of varying reflectance
        block_h, block_w = max(h // 4, 1), max(w // 4, 1)
        grid_y = (np.arange(h) // block_h) % 4
        grid_x = (np.arange(w) // block_w) % 4
        level = (grid_y[:, np.newaxis] * 4 + grid_x[np.newaxis, :]) / 16.0
        linear = (0.05 + 0.9 * level) * (white_level - black_level)
    else:
        # Uniform half-scale exposure
        linear = np.full((h, w), 0.5 * (white_level - black_level), dtype=np.float64)

    raw_data = np.clip(linear + black_level, black_level, white_level).astype(np.uint16)

    # Encode Bayer pattern tag values
    pattern_map = {'R': 0, 'G': 1, 'B': 2}
    cfa_bytes = tuple(pattern_map.get(c, 1) for c in pattern.upper()[:4])

    dng_tags = [
        (50706, 'B', 4, (1, 4, 0, 0), False),             # DNGVersion: 1.4.0.0
        (50707, 'B', 4, (1, 1, 0, 0), False),             # DNGBackwardVersion: 1.1.0.0
        (50708, 's', 14, 'SyntheticRawV1\x00', False),     # UniqueCameraModel
        (50713, 'H', 2, (2, 2), False),                   # BlackLevelRepeatDim
        (50714, 'I', 1, (int(black_level),), False),       # BlackLevel
        (50717, 'I', 1, (int(white_level),), False),       # WhiteLevel
        (33421, 'H', 2, (2, 2), False),                   # CFARepeatPatternDim
        (33422, 'B', 4, cfa_bytes, False),                # CFAPattern
    ]

    os.makedirs(os.path.dirname(os.path.abspath(output_dng_path)), exist_ok=True)
    tifffile.imwrite(
        output_dng_path,
        raw_data,
        photometric='cfa',
        extratags=dng_tags
    )

    return os.path.abspath(output_dng_path)
