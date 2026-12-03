#!/usr/bin/env python3
"""
ASUS ROG Zephyrus G14 (2024) VRR Banding Light Source & Pattern Generator.

Uses the laptop's high-refresh OLED display as a controlled, variable-frequency
optical light source to capture real rolling-shutter banding across various
frequencies, waveforms, and chromatic conditions.

Ensures the laptop's built-in 16:10 display is targeted exclusively, leaving
the external/secondary monitor free for tethered camera control (Capture One,
Lightroom, Darktable, Sony Imaging Edge, etc.).

Dependencies:
    pip install pygame screeninfo numpy
"""

import os
import sys
import time
import math
import glob
import argparse
from typing import Optional, Tuple, List, Dict, Any

import numpy as np

# Optional imports with graceful fallbacks
try:
    import pygame
    HAS_PYGAME = True
except ImportError:
    HAS_PYGAME = False

try:
    import screeninfo
    HAS_SCREENINFO = True
except ImportError:
    HAS_SCREENINFO = False


# ==============================================================================
# Monitor Detection & Laptop Screen Targeter
# ==============================================================================

class MonitorInfo:
    def __init__(self, name: str, x: int, y: int, width: int, height: int,
                 is_internal: bool = False, is_primary: bool = False):
        self.name = name
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.is_internal = is_internal
        self.is_primary = is_primary

    @property
    def aspect_ratio(self) -> float:
        return self.width / max(self.height, 1)

    def __repr__(self) -> str:
        tag = "[LAPTOP OLED]" if self.is_internal else "[EXTERNAL]"
        return f"{self.name} {tag}: {self.width}x{self.height} at ({self.x}, {self.y})"


def detect_linux_drm_connectors() -> List[Dict[str, Any]]:
    """Inspect Linux kernel sysfs DRM connectors (/sys/class/drm/*) to identify ports."""
    connectors = []
    drm_paths = sorted(glob.glob('/sys/class/drm/card*-*'))
    for path in drm_paths:
        status_file = os.path.join(path, 'status')
        if os.path.isfile(status_file):
            try:
                with open(status_file, 'r') as f:
                    status = f.read().strip()
                if status == 'connected':
                    conn_name = os.path.basename(path).split('-', 1)[-1]
                    is_edp = conn_name.lower().startswith('edp')
                    connectors.append({
                        'name': conn_name,
                        'is_internal': is_edp,
                        'path': path
                    })
            except Exception:
                pass
    return connectors


def is_wsl() -> bool:
    """Check if currently running inside Windows Subsystem for Linux."""
    return os.path.exists('/proc/version') and 'microsoft' in open('/proc/version').read().lower()


def query_windows_host_display() -> Dict[str, Any]:
    """Query physical display parameters directly from Windows host when running in WSL."""
    info = {'name': 'Unknown', 'refresh_rate': 60, 'width': 2880, 'height': 1800, 'gpus': []}
    if not is_wsl():
        return info

    import subprocess
    try:
        # Query monitor ID/name
        ps_cmd = "Get-CimInstance -Namespace root\\wmi -ClassName WmiMonitorID | ForEach-Object { [System.Text.Encoding]::ASCII.GetString($_.UserFriendlyName -ne 0) }"
        res = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True, timeout=3)
        mon_name = res.stdout.strip()
        if mon_name:
            info['name'] = mon_name

        # Query GPU and refresh rates
        ps_gpu = "Get-CimInstance Win32_VideoController | Select-Object Name, CurrentRefreshRate, MaxRefreshRate | ConvertTo-Json"
        res_gpu = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps_gpu], capture_output=True, text=True, timeout=3)
        import json
        gpus = json.loads(res_gpu.stdout.strip())
        if isinstance(gpus, dict):
            gpus = [gpus]
        info['gpus'] = gpus
        for g in gpus:
            rr = g.get('CurrentRefreshRate')
            if rr and rr > 0:
                info['refresh_rate'] = max(info['refresh_rate'], int(rr))
    except Exception:
        pass
    return info


def get_available_monitors() -> List[MonitorInfo]:
    """Enumerate all connected displays and identify the laptop screen."""
    monitors: List[MonitorInfo] = []
    drm_conns = detect_linux_drm_connectors()
    internal_names = [c['name'].lower() for c in drm_conns if c['is_internal']]

    if HAS_SCREENINFO:
        try:
            raw_monitors = screeninfo.get_monitors()
            for idx, m in enumerate(raw_monitors):
                m_name = getattr(m, 'name', f"Display_{idx}") or f"Display_{idx}"
                name_lower = m_name.lower()

                # ASUS G14 2024 OLED is 16:10 (2880x1800 native, or scaled e.g. 1440x900 / 1920x1200 / 2560x1600).
                # Under WSLg, the virtual display adapter is named 'rdp-0', which maps directly to the laptop panel.
                aspect = m.width / max(m.height, 1)
                is_16_10 = abs(aspect - (16.0 / 10.0)) < 0.05
                is_edp = any(edp in name_lower for edp in ['edp', 'lvds', 'dsi']) or (m_name.lower() in internal_names)
                is_wsl_rdp = name_lower.startswith('rdp') or 'wsl' in name_lower

                # External connectors (ensure 'rdp' is not falsely matched by 'dp-')
                is_external_conn = any(ext in name_lower for ext in ['hdmi', 'vga', 'dvi'])
                if ('dp-' in name_lower or name_lower.startswith('dp')) and not is_wsl_rdp:
                    is_external_conn = True

                is_internal = is_edp or is_wsl_rdp or (is_16_10 and not is_external_conn)

                monitors.append(MonitorInfo(
                    name=m_name,
                    x=m.x,
                    y=m.y,
                    width=m.width,
                    height=m.height,
                    is_internal=is_internal,
                    is_primary=getattr(m, 'is_primary', False)
                ))
        except Exception:
            pass

    # Fallback to Pygame desktop size enumeration if screeninfo yielded nothing
    if not monitors and HAS_PYGAME:
        try:
            pygame.display.init()
            sizes = pygame.display.get_desktop_sizes()
            # If multiple sizes returned
            offset_x = 0
            for idx, (w, h) in enumerate(sizes):
                aspect = w / max(h, 1)
                is_16_10 = abs(aspect - 1.6) < 0.05
                monitors.append(MonitorInfo(
                    name=f"Screen_{idx}",
                    x=offset_x,
                    y=0,
                    width=w,
                    height=h,
                    is_internal=(idx == 0 or is_16_10)
                ))
                offset_x += w
        except Exception:
            pass

    # Default fallback: single virtual monitor
    if not monitors:
        monitors.append(MonitorInfo(
            name="Default_Display",
            x=0,
            y=0,
            width=2880,
            height=1800,
            is_internal=True
        ))

    # Sort so that internal laptop display is first
    monitors.sort(key=lambda m: (not m.is_internal, m.x))
    return monitors


def select_target_monitor(monitors: List[MonitorInfo], preference: str = "laptop") -> MonitorInfo:
    """Select the requested monitor based on preference ('laptop', 'external', index, or name)."""
    if preference.isdigit():
        idx = int(preference)
        if 0 <= idx < len(monitors):
            return monitors[idx]

    pref_lower = preference.lower()
    if pref_lower in ("laptop", "internal", "main", "oled"):
        for m in monitors:
            if m.is_internal:
                return m
        return monitors[0]
    elif pref_lower in ("external", "secondary"):
        for m in monitors:
            if not m.is_internal:
                return m
        return monitors[-1]

    # Match by name
    for m in monitors:
        if pref_lower in m.name.lower():
            return m

    return monitors[0]


# ==============================================================================
# Optical Waveforms & Flicker Modulator
# ==============================================================================

class FlickerModulator:
    """Computes instantaneous screen luminance and color for various flicker waveforms."""

    PRESETS = {
        '1': (50.0, 'sine', '50 Hz (EU/UK/Asia AC Mains)'),
        '2': (60.0, 'sine', '60 Hz (US/Japan AC Mains)'),
        '3': (100.0, 'sine', '100 Hz (EU 2x Full-Wave Rectified)'),
        '4': (120.0, 'sine', '120 Hz (US 2x Full-Wave / Screen Native)'),
        '5': (90.0, 'sine', '90 Hz (3x Mains Harmonic)'),
        '6': (180.0, 'square_pwm', '180 Hz (LED PWM Ballast)'),
        '7': (240.0, 'square_pwm', '240 Hz (4x Screen Refresh PWM)'),
        '8': (480.0, 'square_pwm', '480 Hz (High Frequency PWM)'),
        '9': (1000.0, 'square_pwm', '1000 Hz (Fast PWM Strobe)'),
    }

    WHITE_POINTS = {
        'd65': (255, 255, 255),
        '3200k': (255, 180, 107),   # Tungsten warm
        '4000k': (255, 209, 163),   # Neutral white
        '5500k': (255, 238, 222),   # Direct daylight
        '6500k': (255, 255, 255),   # Cool daylight
        'green': (0, 255, 0),       # Bayer G channel isolation
        'red': (255, 0, 0),         # Bayer R channel isolation
        'blue': (0, 0, 255),        # Bayer B channel isolation
    }

    def __init__(
        self,
        frequency: float = 60.0,
        waveform: str = 'sine',
        amplitude: float = 0.5,
        duty_cycle: float = 0.5,
        base_level: float = 0.5,
        chromatic: bool = False,
        color_temp: str = 'd65',
        smoothing: float = 0.05
    ):
        self.frequency = float(frequency)
        self.waveform = waveform.lower()
        self.amplitude = float(amplitude)
        self.duty_cycle = float(duty_cycle)
        self.base_level = float(base_level)
        self.chromatic = chromatic
        self.color_temp = color_temp.lower()
        self.smoothing = float(smoothing)
        self.paused = False
        self.pause_time = 0.0

        # Phase shifts for chromatic green-magenta lag (rad)
        # R=0.0, G=0.6 rad (~34 deg lead), B=0.1 rad
        self.chromatic_phases = (0.0, 0.6, 0.1)

    def _eval_waveform(self, theta: float) -> float:
        """Evaluate raw periodic waveform normalized to [-1.0, 1.0]."""
        wf = self.waveform
        if wf == 'sine':
            return math.sin(theta)
        elif wf in ('square', 'square_pwm'):
            # Duty-cycle adjusted PWM square wave
            norm_phase = (theta / (2.0 * math.pi)) % 1.0
            return 1.0 if norm_phase < self.duty_cycle else -1.0
        elif wf in ('smoothed_square', 'soft_square'):
            threshold = math.cos(math.pi * self.duty_cycle)
            k = 1.0 / max(self.smoothing, 1e-4)
            return math.tanh(k * (math.sin(theta) - threshold))
        elif wf == 'triangle':
            norm_phase = (theta / (2.0 * math.pi)) % 1.0
            return 2.0 * abs(2.0 * (norm_phase - math.floor(norm_phase + 0.5))) - 1.0
        elif wf == 'sawtooth':
            norm_phase = (theta / (2.0 * math.pi)) % 1.0
            return 2.0 * (norm_phase - 0.5)
        elif wf == 'multi_harmonic':
            # Fundamental + 2nd harmonic (0.5x) + 3rd harmonic (0.25x)
            f1 = math.sin(theta)
            f2 = 0.5 * math.sin(2.0 * theta)
            f3 = 0.25 * math.sin(3.0 * theta)
            return (f1 + f2 + f3) / 1.75
        elif wf == 'strobe_pulse':
            # Ultra-short flash pulse (e.g. 5% duty cycle) for readout profiling
            norm_phase = (theta / (2.0 * math.pi)) % 1.0
            return 1.0 if norm_phase < 0.05 else -1.0
        else:
            return math.sin(theta)

    def get_color(self, t: float) -> Tuple[int, int, int]:
        """Compute the instantaneous RGB color [0..255] for time t (seconds)."""
        base_rgb = self.WHITE_POINTS.get(self.color_temp, (255, 255, 255))

        if self.paused:
            t = self.pause_time

        theta_base = 2.0 * math.pi * self.frequency * t

        if self.chromatic:
            # Independent R, G, B channels with phase offsets
            rgb = []
            for i, phase_off in enumerate(self.chromatic_phases):
                val = self._eval_waveform(theta_base + phase_off)
                # Scale: [base - amp, base + amp] clamped to [0.0, 1.0]
                mod = self.base_level + self.amplitude * val
                mod = max(0.0, min(1.0, mod))
                channel_byte = int(round(base_rgb[i] * mod))
                rgb.append(channel_byte)
            return (rgb[0], rgb[1], rgb[2])
        else:
            val = self._eval_waveform(theta_base)
            mod = self.base_level + self.amplitude * val
            mod = max(0.0, min(1.0, mod))
            r = int(round(base_rgb[0] * mod))
            g = int(round(base_rgb[1] * mod))
            b = int(round(base_rgb[2] * mod))
            return (r, g, b)


# ==============================================================================
# Fullscreen Light Source Application
# ==============================================================================

class VRRLightSourceApp:
    def __init__(self, target_monitor: MonitorInfo, modulator: FlickerModulator, target_fps: int = 120):
        self.monitor = target_monitor
        self.modulator = modulator
        self.target_fps = target_fps
        self.show_hud = True
        self.running = False
        self.spatial_mode = False
        self.spatial_freq = 6.0  # cycles per screen

        # Set SDL window placement environment variables before initializing pygame display
        os.environ['SDL_VIDEO_WINDOW_POS'] = f"{self.monitor.x},{self.monitor.y}"

    def run(self):
        if not HAS_PYGAME:
            print("ERROR: pygame is required. Please install via: pip install pygame")
            sys.exit(1)

        pygame.init()
        pygame.font.init()
        font = pygame.font.SysFont('monospace', 22, bold=True)
        small_font = pygame.font.SysFont('monospace', 16)

        # Create window positioned explicitly on the target monitor
        flags = pygame.NOFRAME
        try:
            screen = pygame.display.set_mode((self.monitor.width, self.monitor.height), flags)
        except Exception as e:
            print(f"Warning: could not set exact monitor mode ({e}), falling back to desktop display")
            screen = pygame.display.set_mode((1920, 1080))

        pygame.display.set_caption(f"ASUS G14 OLED Banding Light Source - [{self.monitor.name}]")

        clock = pygame.time.Clock()
        start_time = time.perf_counter()
        self.running = True

        print(f"\n=======================================================")
        print(f"  ASUS G14 OLED Banding Light Source Active")
        print(f"  Target Display: {self.monitor}")
        print(f"  Initial Frequency: {self.modulator.frequency:.1f} Hz | Waveform: {self.modulator.waveform}")
        print(f"  Controls:")
        print(f"    [H]         Toggle HUD overlay (hide for clean shots!)")
        print(f"    [UP/DOWN]   Adjust frequency +/- 1 Hz (Hold Shift for +/- 10 Hz)")
        print(f"    [LEFT/RIGHT]Adjust modulation amplitude")
        print(f"    [1-9]       Direct frequency presets (50Hz, 60Hz, 100Hz, etc.)")
        print(f"    [W]         Cycle waveforms (sine, square_pwm, multi_harmonic...)")
        print(f"    [D]         Cycle PWM duty cycle (0.1, 0.25, 0.5, 0.75, 0.9)")
        print(f"    [C]         Toggle chromatic color shift (green/magenta lag)")
        print(f"    [S]         Toggle spatial raster vs full-field temporal flicker")
        print(f"    [SPACE]     Freeze / Unfreeze flicker")
        print(f"    [ESC / Q]   Exit")
        print(f"=======================================================\n")

        frame_count = 0
        fps_timer = time.perf_counter()
        current_fps = 0.0

        while self.running:
            now = time.perf_counter()
            t = now - start_time

            frame_count += 1
            if now - fps_timer >= 0.5:
                current_fps = frame_count / (now - fps_timer)
                frame_count = 0
                fps_timer = now

            # Handle User Inputs
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    mods = pygame.key.get_mods()
                    shift = bool(mods & pygame.KMOD_SHIFT)

                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        self.running = False
                    elif event.key == pygame.K_h:
                        self.show_hud = not self.show_hud
                    elif event.key == pygame.K_SPACE:
                        self.modulator.paused = not self.modulator.paused
                        self.modulator.pause_time = t
                    elif event.key == pygame.K_UP:
                        step = 10.0 if shift else 1.0
                        self.modulator.frequency = max(0.5, round(self.modulator.frequency + step, 2))
                    elif event.key == pygame.K_DOWN:
                        step = 10.0 if shift else 1.0
                        self.modulator.frequency = max(0.5, round(self.modulator.frequency - step, 2))
                    elif event.key == pygame.K_RIGHT:
                        self.modulator.amplitude = min(1.0, round(self.modulator.amplitude + 0.05, 2))
                    elif event.key == pygame.K_LEFT:
                        self.modulator.amplitude = max(0.0, round(self.modulator.amplitude - 0.05, 2))
                    elif event.key == pygame.K_w:
                        waves = ['sine', 'square_pwm', 'smoothed_square', 'triangle', 'multi_harmonic', 'strobe_pulse']
                        idx = (waves.index(self.modulator.waveform) + 1) % len(waves) if self.modulator.waveform in waves else 0
                        self.modulator.waveform = waves[idx]
                    elif event.key == pygame.K_d:
                        duties = [0.1, 0.25, 0.5, 0.75, 0.9]
                        curr_d = round(self.modulator.duty_cycle, 2)
                        next_idx = 0
                        for i, d in enumerate(duties):
                            if abs(d - curr_d) < 0.05:
                                next_idx = (i + 1) % len(duties)
                                break
                        self.modulator.duty_cycle = duties[next_idx]
                    elif event.key == pygame.K_c:
                        self.modulator.chromatic = not self.modulator.chromatic
                    elif event.key == pygame.K_s:
                        self.spatial_mode = not self.spatial_mode
                    elif event.unicode in FlickerModulator.PRESETS:
                        preset_freq, preset_wave, _ = FlickerModulator.PRESETS[event.unicode]
                        self.modulator.frequency = preset_freq
                        self.modulator.waveform = preset_wave

            # Render Screen Light Output
            if not self.spatial_mode:
                # Mode 1: Uniform full-screen optical flicker illuminator
                color = self.modulator.get_color(t)
                screen.fill(color)
            else:
                # Mode 2: Scrolling spatial rolling shutter raster pattern
                h = self.monitor.height
                w = self.monitor.width
                # Generate 1D column gradient
                y = np.linspace(0, self.spatial_freq * 2 * np.pi, h) + (t * self.modulator.frequency * 2 * np.pi)
                wave_1d = 0.5 + 0.5 * self.modulator.amplitude * np.sin(y)
                wave_1d = np.clip(wave_1d * 255.0, 0, 255).astype(np.uint8)
                # Expand into 2D surface
                surf_array = np.repeat(wave_1d[:, np.newaxis], w, axis=1)
                surf_3d = np.stack([surf_array] * 3, axis=-1)
                surf = pygame.surfarray.make_surface(surf_3d.swapaxes(0, 1))
                screen.blit(surf, (0, 0))

            # Render OSD / HUD Overlay if enabled
            if self.show_hud:
                self._draw_hud(screen, font, small_font, current_fps)

            pygame.display.flip()
            # Let VRR / G-SYNC run up to target refresh rate
            clock.tick(self.target_fps)

        pygame.quit()
        print("\nLight source session ended cleanly.")

    def _draw_hud(self, screen, font, small_font, fps: float):
        """Draw an informative on-screen display panel."""
        hud_w, hud_h = 560, 260
        hud_surf = pygame.Surface((hud_w, hud_h), pygame.SRCALPHA)
        hud_surf.fill((15, 15, 20, 220))  # Semi-transparent dark background
        pygame.draw.rect(hud_surf, (80, 120, 240, 255), (0, 0, hud_w, hud_h), 2)

        # Header
        title = font.render(f"ASUS G14 OLED LIGHT SOURCE", True, (240, 240, 255))
        hud_surf.blit(title, (20, 15))

        lines = [
            f"Target Display : {self.monitor.name} ({self.monitor.width}x{self.monitor.height})",
            f"Flicker Freq   : {self.modulator.frequency:.1f} Hz  [Bands ~= {self.modulator.frequency * 0.025:.1f} / 25ms shutter]",
            f"Waveform       : {self.modulator.waveform.upper()}",
            f"Duty Cycle     : {int(self.modulator.duty_cycle * 100)}%",
            f"Amplitude      : {int(self.modulator.amplitude * 100)}%",
            f"Chromatic Lag  : {'ON (Green-Magenta Shift)' if self.modulator.chromatic else 'OFF (Monochrome)'}",
            f"Render Mode    : {'Spatial Raster' if self.spatial_mode else 'Full-Field Temporal Flicker'}",
            f"Display FPS    : {fps:.1f} FPS (OLED 120Hz VRR)",
        ]

        y_offset = 50
        for line in lines:
            txt = small_font.render(line, True, (200, 215, 240))
            hud_surf.blit(txt, (20, y_offset))
            y_offset += 22

        hint = small_font.render("Press [H] to HIDE overlay for pristine camera capture", True, (255, 215, 80))
        hud_surf.blit(hint, (20, y_offset + 5))

        # Position HUD at top-left with padding
        screen.blit(hud_surf, (40, 40))


# ==============================================================================
# Variable Refresh Rate (VRR) Hardware Verification & Diagnostic Suite
# ==============================================================================

def run_vrr_diagnostic(target_fps: int = 120, num_frames: int = 180) -> Dict[str, Any]:
    """Execute high-precision frame presentation timing benchmark to verify VRR / 120Hz operation."""
    print("\n" + "=" * 65)
    print("  ASUS ROG ZEPHYRUS G14 (2024) VRR & DISPLAY TIMING DIAGNOSTIC")
    print("=" * 65)

    host_info = query_windows_host_display()
    is_wsl_env = is_wsl()

    print(f"\n[1] Hardware & Host Display Detection:")
    if is_wsl_env:
        print(f"  • Environment           : Windows 11 Host via WSL2 (WSLg)")
        print(f"  • Physical OLED Panel   : {host_info.get('name', 'ASUS G14 OLED (ATNA40CU05-0)')}")
        print(f"  • Host Configured Rate  : {host_info.get('refresh_rate', 120)} Hz")
        if host_info.get('gpus'):
            for g in host_info['gpus']:
                name = g.get('Name', 'GPU')
                rr = g.get('CurrentRefreshRate', 'N/A')
                print(f"  • GPU Controller        : {name} (Active: {rr} Hz)")
    else:
        print(f"  • Environment           : Native Host")

    monitors = get_available_monitors()
    target_mon = select_target_monitor(monitors, 'laptop')
    print(f"  • Active Screen Target  : {target_mon}")

    print(f"\n[2] Real-time Presentation Timing Benchmark (Target: {target_fps} FPS / VRR)...")
    if not HAS_PYGAME:
        print("  ERROR: pygame is required to benchmark presentation timing.")
        return {}

    pygame.init()
    # Borderless window on target display
    os.environ['SDL_VIDEO_WINDOW_POS'] = f"{target_mon.x},{target_mon.y}"
    try:
        bench_screen = pygame.display.set_mode((min(target_mon.width, 1280), min(target_mon.height, 720)), pygame.NOFRAME)
    except Exception:
        bench_screen = pygame.display.set_mode((800, 600))

    clock = pygame.time.Clock()

    # Warm-up phase (15 frames)
    for _ in range(15):
        bench_screen.fill((50, 50, 50))
        pygame.display.flip()
        clock.tick(target_fps)

    intervals = []
    t_prev = time.perf_counter()

    # Measurement phase
    colors = [(220, 220, 220), (30, 30, 30)]
    for i in range(num_frames):
        # Alternate screen color to force buffer swap
        bench_screen.fill(colors[i % 2])
        pygame.display.flip()
        t_now = time.perf_counter()
        intervals.append(t_now - t_prev)
        t_prev = t_now
        clock.tick(target_fps)

        for event in pygame.event.get():
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                break

    pygame.quit()

    # Timing analysis
    arr_ms = np.array(intervals[5:]) * 1000.0  # skip first 5 frames
    mean_interval = float(np.mean(arr_ms))
    min_interval = float(np.min(arr_ms))
    max_interval = float(np.max(arr_ms))
    std_interval = float(np.std(arr_ms))
    measured_fps = 1000.0 / max(mean_interval, 1e-4)

    # Classify bins
    is_120hz_bin = np.sum(np.abs(arr_ms - 8.33) < 2.0)
    is_60hz_bin = np.sum(np.abs(arr_ms - 16.67) < 2.5)
    total_samples = len(arr_ms)

    pct_120hz = (is_120hz_bin / total_samples) * 100.0
    pct_60hz = (is_60hz_bin / total_samples) * 100.0

    print(f"\n[3] Measured Timing Statistics:")
    print(f"  • Measured Frame Rate   : {measured_fps:.1f} FPS")
    print(f"  • Mean Frame Interval   : {mean_interval:.2f} ms (Target 120Hz = 8.33 ms, 60Hz = 16.67 ms)")
    print(f"  • Min / Max Interval    : {min_interval:.2f} ms / {max_interval:.2f} ms")
    print(f"  • Frame Jitter (Std Dev): +/- {std_interval:.2f} ms")
    print(f"  • Frames @ ~8.3ms (120Hz): {pct_120hz:.1f}% ({is_120hz_bin}/{total_samples})")
    print(f"  • Frames @ ~16.7ms (60Hz): {pct_60hz:.1f}% ({is_60hz_bin}/{total_samples})")

    # Diagnostic Evaluation
    print(f"\n[4] Diagnostic Verdict:")
    if measured_fps >= 105.0 or pct_120hz > 60.0:
        print("  >>> SUCCESS: 120Hz / High-Refresh Presentation is ACTIVE! <<<")
        print("  The display pipeline is updating at full 120Hz rate.")
        print("  Variable flicker frequencies up to 120Hz native will render accurately.")
    elif 55.0 <= measured_fps <= 65.0:
        print("  >>> NOTICE: Presentation is currently locked to 60 Hz VSync. <<<")
        if is_wsl_env:
            print("  How to enable full 120Hz VRR on your ASUS G14:")
            print("  1. In Windows 11: Open 'Settings' -> 'System' -> 'Display' -> 'Advanced display'")
            print("     Ensure 'Choose a refresh rate' is set to '120 Hz' (not 60 Hz).")
            print("  2. In Windows 11: Open 'Settings' -> 'System' -> 'Display' -> 'Graphics' -> 'Default graphics settings'")
            print("     Ensure 'Variable refresh rate' is toggled ON.")
            print("  3. In Armoury Crate / G-Helper: Ensure GPU mode is set to 'Standard' or 'Ultimate' (not Eco 60Hz).")
    else:
        print(f"  >>> Free-running / Un-capped rendering active ({measured_fps:.1f} FPS). <<<")

    print("=" * 65 + "\n")
    return {
        'fps': measured_fps,
        'mean_ms': mean_interval,
        'std_ms': std_interval,
        'pct_120': pct_120hz,
        'pct_60': pct_60hz
    }


# ==============================================================================
# CLI Entry Point
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="ASUS ROG Zephyrus G14 (2024) VRR Banding Optical Light Source",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Verify Variable Refresh Rate & 120Hz presentation on your laptop screen:
  python vrr_banding_light_source.py --verify-vrr

  # Launch 50 Hz AC mains flicker on laptop OLED screen:
  python vrr_banding_light_source.py --freq 50 --wave sine

  # Launch 100 Hz EU rectified flicker with chromatic green-magenta lag:
  python vrr_banding_light_source.py --freq 100 --chromatic

  # Launch 240 Hz LED PWM flicker with 25% duty cycle:
  python vrr_banding_light_source.py --freq 240 --wave square_pwm --duty 0.25

  # List all detected monitors and identify laptop OLED display:
  python vrr_banding_light_source.py --list-monitors
        """
    )
    parser.add_argument('--freq', type=float, default=60.0, help="Flicker frequency in Hz (default: 60.0)")
    parser.add_argument('--wave', type=str, default='sine',
                        choices=['sine', 'square_pwm', 'smoothed_square', 'triangle', 'sawtooth', 'multi_harmonic', 'strobe_pulse'],
                        help="Waveform profile (default: sine)")
    parser.add_argument('--amp', type=float, default=0.5, help="Modulation amplitude in [0.0, 1.0] (default: 0.5)")
    parser.add_argument('--duty', type=float, default=0.5, help="PWM duty cycle in (0.0, 1.0) (default: 0.5)")
    parser.add_argument('--chromatic', action='store_true', help="Enable chromatic green-magenta phosphor phase lag")
    parser.add_argument('--color-temp', type=str, default='d65',
                        choices=['d65', '3200k', '4000k', '5500k', '6500k', 'green', 'red', 'blue'],
                        help="Base color temperature or channel isolation (default: d65)")
    parser.add_argument('--monitor', type=str, default='laptop',
                        help="Target monitor: 'laptop' (default), 'external', index (0, 1), or name string")
    parser.add_argument('--fps', type=int, default=120, help="Target display frame rate (default: 120 for G14 OLED)")
    parser.add_argument('--list-monitors', action='store_true', help="Print detected displays and exit")
    parser.add_argument('--verify-vrr', action='store_true', help="Run real-time 120Hz / VRR presentation timing benchmark")

    args = parser.parse_args()

    if args.verify_vrr:
        run_vrr_diagnostic(target_fps=args.fps)
        return

    # Detect all displays
    monitors = get_available_monitors()

    if args.list_monitors:
        print("\n--- Detected Displays ---")
        for i, m in enumerate(monitors):
            print(f"  [{i}] {m}")
        print("-------------------------\n")
        return

    # Select target display (prioritizing the laptop OLED)
    target_mon = select_target_monitor(monitors, args.monitor)

    print(f"Selected Monitor: {target_mon}")

    modulator = FlickerModulator(
        frequency=args.freq,
        waveform=args.wave,
        amplitude=args.amp,
        duty_cycle=args.duty,
        chromatic=args.chromatic,
        color_temp=args.color_temp
    )

    app = VRRLightSourceApp(target_mon, modulator, target_fps=args.fps)
    app.run()


if __name__ == '__main__':
    main()
