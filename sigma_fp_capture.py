#!/usr/bin/env python3
"""
sigma_fp_capture.py

Automated capture utility for Sigma fp / fp L cameras over USB-C.
Captures paired clean (slow shutter on tripod averaging out PWM cycles)
and banded (fast electronic rolling shutter) DNG images with exposure-equivalent
ISO compensation for training and validating deep-learning debanding models (e.g. Restormer).

Output structure matches Restormer paired dataset requirements:
    <output_dir>/
        clean/
            SDIM_0001.DNG
        banded/
            SDIM_0001.DNG
        session_metadata.json
"""

import os
import sys
import time
import json
import math
import argparse
import collections
import collections.abc
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional, Dict, Any

# Python 3.10+ / 3.14 compatibility patch for legacy libraries (ptpy & construct)
if not hasattr(collections, 'Sequence'):
    collections.Sequence = collections.abc.Sequence
if not hasattr(collections, 'Mapping'):
    collections.Mapping = collections.abc.Mapping
if not hasattr(collections, 'MutableMapping'):
    collections.MutableMapping = collections.abc.MutableMapping
if not hasattr(collections, 'Iterable'):
    collections.Iterable = collections.abc.Iterable
if not hasattr(collections, 'Callable'):
    collections.Callable = collections.abc.Callable

try:
    import construct.core
    construct.core.collections = collections
except Exception:
    pass

# Graceful optional imports
try:
    import gphoto2 as gp
    HAS_GPHOTO2 = True
except ImportError:
    HAS_GPHOTO2 = False

try:
    from sigma_ptpy import SigmaPTPy
    from sigma_ptpy.schema import SnapCommand
    HAS_SIGMA_PTPY = True
except ImportError:
    HAS_SIGMA_PTPY = False

try:
    import ptpy
    HAS_PTPY = True
except ImportError:
    HAS_PTPY = False


# ==============================================================================
# Exposure Planner & Math Models
# ==============================================================================

@dataclass
class ExposurePair:
    pair_index: int
    clean_shutter: str
    clean_shutter_s: float
    clean_iso: str
    clean_iso_val: float
    banded_shutter: str
    banded_shutter_s: float
    banded_iso: str
    banded_iso_val: float
    ev_residual: float       # Residual exposure difference in stops (clean vs banded)
    iso_capped: bool         # Whether banded ISO hit the camera's max limit
    shutter_ratio: float     # Ratio of clean exposure time / banded exposure time


class BandingExposurePlanner:
    """Calculates reciprocal ISO settings for given shutter pairs to maintain constant exposure."""

    # Common standard 1/3-stop ISO progression up to 102400 (supported by Sigma fp L)
    DEFAULT_ISOS: List[str] = [
        "100", "125", "160", "200", "250", "320", "400", "500", "640", "800",
        "1000", "1250", "1600", "2000", "2500", "3200", "4000", "5000", "6400",
        "8000", "10000", "12800", "16000", "20000", "25600", "32000", "40000",
        "51200", "64000", "80000", "102400"
    ]

    DEFAULT_SHUTTERS: List[str] = [
        "1/250", "1/500", "1/1000", "1/2000", "1/4000", "1/8000"
    ]

    def __init__(self, available_isos: Optional[List[str]] = None, max_iso: int = 102400):
        self.available_isos = available_isos or self.DEFAULT_ISOS
        self.max_iso = max_iso
        self._parsed_isos = self._parse_and_sort_isos(self.available_isos)

    @staticmethod
    def _parse_and_sort_isos(iso_list: List[str]) -> List[Tuple[float, str]]:
        parsed = []
        for s in iso_list:
            try:
                # Handle possible strings like 'ISO 100', '100', etc.
                cleaned = s.upper().replace('ISO', '').strip()
                val = float(cleaned)
                parsed.append((val, s))
            except ValueError:
                continue
        parsed.sort(key=lambda x: x[0])
        return parsed

    @staticmethod
    def shutter_to_seconds(shutter_str: str) -> float:
        """Parse fractional string ('1/1000', '1/8') or decimal ('0.5') to float seconds."""
        s = shutter_str.strip()
        if '/' in s:
            parts = s.split('/')
            if len(parts) == 2:
                num = float(parts[0])
                den = float(parts[1])
                if den == 0:
                    raise ValueError(f"Invalid shutter denominator: {shutter_str}")
                return num / den
        return float(s)

    def snap_to_nearest_iso(self, target_iso: float) -> Tuple[str, float, float, bool]:
        """
        Finds the closest available ISO string to target_iso.
        Returns: (iso_str, actual_iso_val, ev_residual, was_capped)
        """
        if not self._parsed_isos:
            target_clamped = min(target_iso, self.max_iso)
            return str(int(round(target_clamped))), float(target_clamped), 0.0, target_iso > self.max_iso

        capped = False
        target_val = target_iso
        if target_val > self.max_iso:
            target_val = self.max_iso
            capped = True

        # Find closest ISO in log2 (photographic stop) space
        best_diff = float('inf')
        best_val = self._parsed_isos[0][0]
        best_str = self._parsed_isos[0][1]

        target_log = math.log2(max(target_val, 1.0))
        for val, raw_str in self._parsed_isos:
            if val > self.max_iso:
                continue
            diff = abs(math.log2(val) - target_log)
            if diff < best_diff:
                best_diff = diff
                best_val = val
                best_str = raw_str

        # EV residual: EV = log2(target / chosen). Positive means image will be darker than target.
        ev_residual = math.log2(target_iso / max(best_val, 1e-4))
        return best_str, best_val, ev_residual, capped

    def plan_pair(
        self,
        pair_index: int,
        clean_shutter: str,
        clean_iso: str,
        banded_shutter: str
    ) -> ExposurePair:
        t_clean = self.shutter_to_seconds(clean_shutter)
        t_banded = self.shutter_to_seconds(banded_shutter)

        # Parse base clean ISO
        clean_iso_clean = clean_iso.upper().replace('ISO', '').strip()
        clean_iso_val = float(clean_iso_clean)

        # Reciprocity: ISO_banded = ISO_clean * (t_clean / t_banded)
        shutter_ratio = t_clean / max(t_banded, 1e-8)
        target_banded_iso = clean_iso_val * shutter_ratio

        banded_iso_str, banded_iso_val, ev_residual, capped = self.snap_to_nearest_iso(target_banded_iso)

        return ExposurePair(
            pair_index=pair_index,
            clean_shutter=clean_shutter,
            clean_shutter_s=t_clean,
            clean_iso=clean_iso,
            clean_iso_val=clean_iso_val,
            banded_shutter=banded_shutter,
            banded_shutter_s=t_banded,
            banded_iso=banded_iso_str,
            banded_iso_val=banded_iso_val,
            ev_residual=round(ev_residual, 3),
            iso_capped=capped,
            shutter_ratio=round(shutter_ratio, 2)
        )


# ==============================================================================
# Camera Controllers
# ==============================================================================

class BaseCameraController:
    def connect(self) -> None:
        raise NotImplementedError

    def get_available_shutters(self) -> List[str]:
        raise NotImplementedError

    def get_available_isos(self) -> List[str]:
        raise NotImplementedError

    def get_aperture(self) -> Optional[str]:
        raise NotImplementedError

    def set_exposure_settings(self, shutter: str, iso: str) -> None:
        raise NotImplementedError

    def capture_image(self, dest_path: str) -> str:
        raise NotImplementedError

    def close(self) -> None:
        pass


class GPhoto2Controller(BaseCameraController):
    """Camera controller implemented via python-gphoto2 (PTP)."""

    def __init__(self):
        if not HAS_GPHOTO2:
            raise RuntimeError("gphoto2 library not installed. Run: pip install gphoto2")
        self.camera = None
        self.context = None

    def connect(self) -> None:
        self.context = gp.Context()
        print("Connecting to camera via libgphoto2...")

        # Kill any background gvfs process that might hold a partial PTP claim
        try:
            import subprocess
            subprocess.run(["pkill", "-f", "gvfs.*gphoto2"], capture_output=True)
        except Exception:
            pass

        # Use clean autodetect without conflicting duplicate Camera() instances
        self.camera = gp.Camera()
        try:
            self.camera.init(self.context)
        except gp.GPhoto2Error as e:
            error_str = str(e)
            if "-105" in error_str or "Unknown model" in error_str:
                print(f"Notice: Camera needs explicit port match ({e}). Resolving port...")
                port_info_list = gp.PortInfoList()
                port_info_list.load()
                abilities_list = gp.CameraAbilitiesList()
                abilities_list.load(self.context)
                camera_list = abilities_list.detect(port_info_list, self.context)
                
                if not camera_list:
                    raise RuntimeError(
                        "No camera detected on USB ports. Check cable and ensure "
                        "USB Mode is set to 'Camera Control' in camera settings."
                    )
                
                cam_model, cam_port = camera_list[0]
                print(f"Detected: {cam_model} on {cam_port}")
                
                # Assign abilities and port to the existing camera instance
                model_idx = abilities_list.lookup_model(cam_model)
                self.camera.set_abilities(abilities_list[model_idx])
                
                port_idx = port_info_list.lookup_path(cam_port)
                self.camera.set_port_info(port_info_list[port_idx])
                self.camera.init(self.context)
            else:
                raise e

        try:
            summary = self.camera.get_summary(self.context)
            name = "Unknown Camera"
            for line in summary.text.splitlines():
                if "Model" in line or "Camera" in line:
                    name = line
                    break
            print(f"Connected: {name}")
        except Exception:
            print("Connected to camera (PTP interface ready).")

        try:
            summary = self.camera.get_summary(self.context)
            name = "Unknown Camera"
            for line in summary.text.splitlines():
                if "Model" in line or "Camera" in line:
                    name = line
                    break
            print(f"Connected: {name}")
        except Exception:
            print("Connected to camera (PTP interface ready).")

    def _get_config_widget(self, name_candidates: List[str]):
        config = self.camera.get_config(self.context)
        for name in name_candidates:
            try:
                child = config.get_child_by_name(name)
                if child:
                    return config, child
            except Exception:
                pass
        return config, None

    def get_available_shutters(self) -> List[str]:
        config, widget = self._get_config_widget(['shutterspeed', 'shutter-speed', 'exposuretime'])
        if widget and widget.count_choices() > 0:
            return [widget.get_choice(i) for i in range(widget.count_choices())]
        return BandingExposurePlanner.DEFAULT_SHUTTERS

    def get_available_isos(self) -> List[str]:
        config, widget = self._get_config_widget(['iso', 'iso-speed', 'sensitivity'])
        if widget and widget.count_choices() > 0:
            return [widget.get_choice(i) for i in range(widget.count_choices())]
        return BandingExposurePlanner.DEFAULT_ISOS

    def get_aperture(self) -> Optional[str]:
        config, widget = self._get_config_widget(['aperture', 'f-number'])
        if widget:
            try:
                return widget.get_value()
            except Exception:
                pass
        return None

    def set_exposure_settings(self, shutter: str, iso: str) -> None:
        config = self.camera.get_config(self.context)

        # Set shutter speed
        for s_name in ['shutterspeed', 'shutter-speed', 'exposuretime']:
            try:
                widget = config.get_child_by_name(s_name)
                if widget:
                    widget.set_value(shutter)
                    break
            except Exception:
                pass

        # Set ISO
        for iso_name in ['iso', 'iso-speed', 'sensitivity']:
            try:
                widget = config.get_child_by_name(iso_name)
                if widget:
                    widget.set_value(iso)
                    break
            except Exception:
                pass

        self.camera.set_config(config, self.context)

    def capture_image(self, dest_path: str) -> str:
        # Trigger capture
        # The Sigma fp L exposes full 61MP 14-bit Bayer frames.
        # Wait for camera to finish exposing and writing the file.
        print("    Triggering shutter release (61MP 14-bit RAW DNG)...")
        
        # Trigger capture
        file_path = self.camera.capture(gp.GP_CAPTURE_IMAGE, self.context)
        print(f"    Camera created: {file_path.folder}/{file_path.name}")

        # Download the full-resolution uncompressed/lossless RAW file
        print(f"    Downloading full 61MP DNG payload over USB-C...")
        camera_file = self.camera.file_get(
            file_path.folder, file_path.name, gp.GP_FILE_TYPE_NORMAL, self.context
        )
        os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
        camera_file.save(dest_path)

        # Sanity check: Ensure downloaded file is genuinely a full-resolution RAW DNG (> 40 MB)
        file_size_bytes = os.path.getsize(dest_path)
        file_size_mb = file_size_bytes / (1024 * 1024)
        print(f"    Downloaded: {file_size_mb:.1f} MB -> {os.path.basename(dest_path)}")

        if file_size_mb < 40.0:
            raise RuntimeError(
                f"Capture verification FAILED: File size is only {file_size_mb:.2f} MB (expected >= 40MB).\n"
                "A full 61MP 14-bit Sigma fp L DNG should be between ~70MB and 120MB.\n"
                "Please verify in the camera menu:\n"
                "  1. Shoot > Image Quality > Format is set to 'DNG' (or 'DNG+JPEG')\n"
                "  2. Shoot > Image Quality > Size is set to '61M' (High)\n"
                "  3. Shoot > Image Quality > Aspect Ratio is set to '3:2'"
            )

        return dest_path

    def close(self) -> None:
        if self.camera:
            try:
                self.camera.exit(self.context)
            except Exception:
                pass


class PTPyController(BaseCameraController):
    """Camera controller implemented via pure-Python ptpy / sigma-ptpy."""

    def __init__(self, min_size_mb: float = 40.0):
        if not HAS_SIGMA_PTPY:
            raise RuntimeError("sigma-ptpy is not installed. Install via: pip install git+https://github.com/makanikai/sigma-ptpy.git")
        self.camera = None
        self._session_ctx = None
        self.min_size_mb = min_size_mb

    def connect(self) -> None:
        print("Connecting to camera via PTP (sigma-ptpy)...")
        from sigma_ptpy import SigmaPTPy, schema, enum
        self.camera = SigmaPTPy(ignore_events=True)
        self._session_ctx = self.camera.session()
        self._session_ctx.__enter__()

        device_info = self.camera.get_device_info()
        print(f"Connected: {device_info.Model} (Manufacturer: {device_info.Manufacturer})")

        print("Initializing Sigma API and locking format to 61MP 14-bit DNG (Manual Mode)...")
        self.camera.config_api()
        # Enforce Manual exposure mode (M), full 61 Megapixel resolution, and raw DNG format (~800 shots counter)
        self.camera.set_cam_data_group2(
            schema.CamDataGroup2(
                ExposureMode=enum.ExposureMode.Manual,
                Resolution=enum.Resolution.High,
                ImageQuality=enum.ImageQuality.DNG
            )
        )
        print("Camera locked to Manual Mode (M), 61MP RAW DNG (High Resolution).")

    def get_available_shutters(self) -> List[str]:
        return BandingExposurePlanner.DEFAULT_SHUTTERS

    def get_available_isos(self) -> List[str]:
        return BandingExposurePlanner.DEFAULT_ISOS

    def get_aperture(self) -> Optional[str]:
        return None

    def set_exposure_settings(self, shutter: str, iso: str) -> None:
        from sigma_ptpy import schema, apex, enum
        t_sec = BandingExposurePlanner.shutter_to_seconds(shutter)
        iso_val = float(iso.upper().replace('ISO', '').strip())

        s_apex = apex.ShutterSpeed2Converter.encode_uint8(float(t_sec))
        iso_apex = apex.ISOSpeedConverter.encode_uint8(float(iso_val))

        print(f"    [Sigma PTP] Setting Shutter: {shutter}s (APEX {s_apex}), ISO: {iso} (APEX {iso_apex})")
        res = self.camera.set_cam_data_group1(
            schema.CamDataGroup1(
                ShutterSpeed=s_apex,
                ISOSpeed=iso_apex,
                ISOAuto=enum.ISOAuto.Manual
            )
        )
        if getattr(res, 'ResponseCode', '') != 'OK':
            print(f"    Notice setting exposure: {res}")

        # Verify applied settings directly from camera registers
        try:
            applied_dg1 = self.camera.get_cam_data_group1()
            applied_s = apex.ShutterSpeed2Converter.decode_uint8(applied_dg1.ShutterSpeed) if applied_dg1.ShutterSpeed is not None else None
            applied_iso = apex.ISOSpeedConverter.decode_uint8(applied_dg1.ISOSpeed) if applied_dg1.ISOSpeed is not None else None
            if applied_s is not None:
                applied_str = f"1/{int(round(1.0 / applied_s))}" if applied_s < 0.99 else f"{applied_s}s"
                print(f"    [Sigma PTP Verified] Applied: Shutter={applied_str}, ISO={applied_iso}")
        except Exception:
            pass

    def capture_image(self, dest_path: str) -> str:
        import struct
        from sigma_ptpy import schema

        print("    Triggering electronic shutter release (61MP 14-bit DNG)...")
        os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)

        # Inspect current image database queue to identify target slot index
        st_pre = self.camera.get_cam_capt_status(0)
        active_slot = getattr(st_pre, 'ImageDBTail', 0)

        # Trigger snap
        cmd = schema.SnapCommand(0x02, 0x01)
        res = self.camera.snap_command(cmd)
        if getattr(res, 'ResponseCode', '') != 'OK':
            print(f"    Notice on snap trigger: {res}")

        # Wait for camera to complete exposure and image processing (CaptStatus == 5 or 32771 / 0x8003)
        print("    Waiting for camera sensor pipeline to expose & generate 61MP DNG...")
        start_wait = time.time()
        ready = False
        fail_status = None
        while time.time() - start_wait < 15.0:
            try:
                st = self.camera.get_cam_capt_status(active_slot)
                if st.CaptStatus in (5, 0x8003):  # ImageGenCompleted or ImageDataStorageCompleted
                    ready = True
                    break
                elif st.CaptStatus in (0x6001, 0x6002, 0x6003, 0x6004, 0x6005):
                    fail_status = st.CaptStatus
                    try:
                        self.camera.clear_image_db_single(active_slot)
                    except Exception:
                        pass
                    break
            except Exception:
                pass
            time.sleep(0.2)

        if fail_status is not None:
            status_map = {
                0x6001: "Autofocus failed (0x6001). Check focus distance or switch lens to MF.",
                0x6002: "Camera buffer full (0x6002).",
                0x6003: "Custom White Balance failed (0x6003).",
                0x6004: "Shutter release blocked / Image generation failed (0x6004). Ensure no menus are open on the camera LCD, camera is not in playback mode, and SD card is not locked.",
                0x6005: "General camera failure (0x6005)."
            }
            msg = status_map.get(fail_status, f"Camera error code: {hex(fail_status)}")
            raise RuntimeError(f"Camera capture failed in slot {active_slot}: {msg}")

        if not ready:
            raise RuntimeError(f"Camera did not complete image generation in slot {active_slot} within 15 seconds.")

        # Query file address and size from PictFileInfo2
        pict_info = self.camera.get_pict_file_info2()
        file_addr = pict_info.FileAddress
        file_size = pict_info.FileSize
        file_name = pict_info.FileName.decode('latin1', errors='ignore') if isinstance(pict_info.FileName, bytes) else str(pict_info.FileName)

        print(f"    Downloading {file_name} ({file_size / (1024*1024):.1f} MB) over USB-C...")

        CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB chunks
        downloaded = 0
        start_dl = time.time()

        with open(dest_path, "wb") as f:
            while downloaded < file_size:
                chunk_len = min(CHUNK_SIZE, file_size - downloaded)
                res_chunk = self.camera.get_big_partial_pict_file(file_addr, downloaded, chunk_len)
                valid_bytes = res_chunk.PartialData[:res_chunk.AcquiredSize]
                if not valid_bytes:
                    break
                f.write(valid_bytes)
                downloaded += len(valid_bytes)
                pct = (downloaded / max(file_size, 1)) * 100.0
                print(f"      Progress: {downloaded / (1024*1024):.1f} / {file_size / (1024*1024):.1f} MB ({pct:.1f}%)", end='\r')

        dl_time = max(time.time() - start_dl, 0.1)
        actual_size_mb = os.path.getsize(dest_path) / (1024 * 1024)
        print(f"\n    Saved: {actual_size_mb:.1f} MB in {dl_time:.1f}s -> {os.path.basename(dest_path)}")

        # Verification check
        if actual_size_mb < self.min_size_mb:
            raise RuntimeError(f"Captured file verification failed: expected >= {self.min_size_mb:.1f}MB, got {actual_size_mb:.1f} MB")

        # Verify integrity with rawpy or tifffile
        try:
            import rawpy
            with rawpy.imread(dest_path) as raw:
                if raw.raw_image.shape != (6344, 9536):
                    raise ValueError(f"Unexpected sensor array dimensions: {raw.raw_image.shape}")
        except Exception as e:
            try:
                import tifffile
                with tifffile.TiffFile(dest_path) as tif:
                    if len(tif.series) < 2:
                        raise ValueError("TIFF series missing raw bayer plane")
            except Exception as e2:
                raise RuntimeError(f"Downloaded DNG file integrity check failed: {e}") from e

        # Free the ring buffer slot in camera memory
        try:
            self.camera.clear_image_db_single(active_slot)
        except Exception:
            pass

        return dest_path

    def close(self) -> None:
        if self.camera:
            try:
                self.camera.close_application()
            except Exception:
                pass
        if self._session_ctx:
            try:
                self._session_ctx.__exit__(None, None, None)
            except Exception:
                pass


class MockCameraController(BaseCameraController):
    """Mock camera controller for testing, simulation, and dry-run execution."""

    def __init__(self):
        self.aperture = "f/2.8"
        self.current_shutter = "1/8"
        self.current_iso = "100"

    def connect(self) -> None:
        print("[MOCK] Connected to simulated SIGMA fp L (USB-C Tethering)")

    def get_available_shutters(self) -> List[str]:
        return [
            "1/8", "1/15", "1/30", "1/60", "1/125", "1/250",
            "1/500", "1/1000", "1/2000", "1/4000", "1/8000"
        ]

    def get_available_isos(self) -> List[str]:
        return BandingExposurePlanner.DEFAULT_ISOS

    def get_aperture(self) -> Optional[str]:
        return self.aperture

    def set_exposure_settings(self, shutter: str, iso: str) -> None:
        self.current_shutter = shutter
        self.current_iso = iso
        print(f"  [MOCK CAM] Applied settings -> Shutter: {shutter}, ISO: {iso}")

    def capture_image(self, dest_path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
        # Write dummy placeholder file if dry-run with mock
        with open(dest_path, "wb") as f:
            f.write(f"DUMMY_RAW_DNG_{self.current_shutter}_{self.current_iso}".encode('utf-8'))
        return dest_path


# ==============================================================================
# Capture Session Manager
# ==============================================================================

class CaptureSession:
    def __init__(
        self,
        controller: BaseCameraController,
        output_dir: str,
        clean_shutter: str = "1/8",
        base_iso: str = "100",
        banded_shutters: Optional[List[str]] = None,
        max_iso: int = 102400,
        settle_ms: int = 500,
        interactive: bool = False,
        cycle_shutters: bool = True,
        burst: int = 1,
        dry_run: bool = False,
        prefix: str = "SDIM_",
        start_idx: Optional[int] = None,
    ):
        self.controller = controller
        self.output_dir = os.path.abspath(output_dir)
        self.clean_shutter = clean_shutter
        self.base_iso = base_iso
        self.banded_shutters = banded_shutters or BandingExposurePlanner.DEFAULT_SHUTTERS
        self.settle_ms = settle_ms
        self.interactive = interactive
        self.cycle_shutters = cycle_shutters
        self.burst = max(1, burst)
        self.dry_run = dry_run
        self.prefix = prefix
        self.start_idx = start_idx

        self.clean_dir = os.path.join(self.output_dir, "clean")
        self.banded_dir = os.path.join(self.output_dir, "banded")
        os.makedirs(self.clean_dir, exist_ok=True)
        os.makedirs(self.banded_dir, exist_ok=True)

        # Initialize exposure planner
        available_isos = self.controller.get_available_isos()
        self.planner = BandingExposurePlanner(available_isos=available_isos, max_iso=max_iso)
        self.metadata_log: List[Dict[str, Any]] = []

    def _get_next_start_index(self) -> int:
        """Scan clean and banded directories for existing files matching prefix and return next index."""
        import re
        max_idx = 0
        pattern = re.compile(r'^' + re.escape(self.prefix) + r'(\d+)', re.IGNORECASE)
        for folder in [self.clean_dir, self.banded_dir]:
            if os.path.isdir(folder):
                for fname in os.listdir(folder):
                    m = pattern.search(fname)
                    if m:
                        try:
                            val = int(m.group(1))
                            if val > max_idx:
                                max_idx = val
                        except ValueError:
                            pass
        return max_idx + 1

    def run(self, num_pairs: int) -> None:
        start_idx = self.start_idx if self.start_idx is not None else self._get_next_start_index()
        print("\n" + "=" * 65)
        print("  SIGMA fp L AUTOMATED BANDED + CLEAN PAIR CAPTURE SESSION")
        print("=" * 65)
        print(f"• Output directory      : {self.output_dir}")
        print(f"• Planned pair count    : {num_pairs}")
        print(f"• Starting index        : {self.prefix}{start_idx:04d}.DNG")
        print(f"• Clean shutter (ref)   : {self.clean_shutter}")
        print(f"• Base clean ISO        : {self.base_iso}")
        print(f"• Banded shutter pool   : {', '.join(self.banded_shutters)}")
        print(f"• Shutter cycle mode    : {'Cycling' if self.cycle_shutters else 'Fixed 1st speed'}")
        print(f"• Burst count           : {self.burst} banded shot(s) per clean shot")
        print(f"• Mode                  : {'DRY RUN (Simulated)' if self.dry_run else 'LIVE CAPTURE'}")
        print("=" * 65 + "\n")

        session_start = time.time()
        curr_idx = start_idx

        for p in range(1, num_pairs + 1):
            if self.cycle_shutters:
                target_banded_shutter = self.banded_shutters[(p - 1) % len(self.banded_shutters)]
            else:
                target_banded_shutter = self.banded_shutters[0]

            pair_plan = self.planner.plan_pair(
                pair_index=p,
                clean_shutter=self.clean_shutter,
                clean_iso=self.base_iso,
                banded_shutter=target_banded_shutter
            )

            # Advance index if collision detected with existing files
            while True:
                candidate_clean = f"{self.prefix}{curr_idx:04d}.DNG"
                candidate_clean_path = os.path.join(self.clean_dir, candidate_clean)
                candidate_banded_path = os.path.join(self.banded_dir, candidate_clean)
                if not os.path.exists(candidate_clean_path) and not os.path.exists(candidate_banded_path):
                    break
                print(f"  [Notice] File {candidate_clean} already exists. Advancing index to prevent overwrite...")
                curr_idx += 1

            clean_filename = f"{self.prefix}{curr_idx:04d}.DNG"
            clean_dest = os.path.join(self.clean_dir, clean_filename)

            print(f"\n--- [Pair {p}/{num_pairs} | File: {clean_filename}] ---")
            print(f"  Clean  Target : {pair_plan.clean_shutter}s @ ISO {pair_plan.clean_iso}")
            print(f"  Banded Target : {pair_plan.banded_shutter}s @ ISO {pair_plan.banded_iso} "
                  f"(Ratio: {pair_plan.shutter_ratio}x, EV residual: {pair_plan.ev_residual:+0.2f} stops"
                  f"{' [ISO CAPPED]' if pair_plan.iso_capped else ''})")

            if self.interactive:
                input("  [PAUSED] Position camera / framing on stage and press ENTER to capture pair...")

            # 1. Capture Clean reference image
            print(f"  [1/2] Capturing Clean Reference -> {clean_filename} ...")
            if not self.dry_run:
                self.controller.set_exposure_settings(pair_plan.clean_shutter, pair_plan.clean_iso)
                time.sleep(self.settle_ms / 1000.0)
                self.controller.capture_image(clean_dest)
            else:
                self.controller.set_exposure_settings(pair_plan.clean_shutter, pair_plan.clean_iso)
                self.controller.capture_image(clean_dest)

            # Settle time between exposures
            time.sleep(self.settle_ms / 1000.0)

            # 2. Capture Banded shot(s)
            banded_files = []
            for b in range(self.burst):
                if self.burst == 1:
                    banded_filename = clean_filename  # 1:1 identical matching basename
                else:
                    banded_filename = f"{self.prefix}{curr_idx:04d}_b{b+1}.DNG"
                banded_dest = os.path.join(self.banded_dir, banded_filename)

                print(f"  [2/2] Capturing Banded Frame ({b+1}/{self.burst}) -> {banded_filename} ...")
                if not self.dry_run:
                    self.controller.set_exposure_settings(pair_plan.banded_shutter, pair_plan.banded_iso)
                    time.sleep(self.settle_ms / 1000.0)
                    self.controller.capture_image(banded_dest)
                else:
                    self.controller.set_exposure_settings(pair_plan.banded_shutter, pair_plan.banded_iso)
                    self.controller.capture_image(banded_dest)
                banded_files.append(banded_filename)

            # Log metadata entry
            pair_meta = asdict(pair_plan)
            pair_meta["clean_file"] = clean_filename
            pair_meta["banded_files"] = banded_files
            pair_meta["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self.metadata_log.append(pair_meta)

            # Advance index for next pair
            curr_idx += 1

        # Save session metadata sidecar JSON (merge if previous metadata exists)
        meta_path = os.path.join(self.output_dir, "session_metadata.json")
        all_pairs = []
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r") as f:
                    prev_data = json.load(f)
                    if isinstance(prev_data.get("pairs"), list):
                        all_pairs.extend(prev_data["pairs"])
            except Exception:
                pass
        all_pairs.extend(self.metadata_log)

        summary_data = {
            "last_session_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_pairs": len(all_pairs),
            "session_new_pairs": num_pairs,
            "burst_per_clean": self.burst,
            "session_elapsed_seconds": round(time.time() - session_start, 2),
            "aperture": self.controller.get_aperture(),
            "pairs": all_pairs
        }
        with open(meta_path, "w") as f:
            json.dump(summary_data, f, indent=2)

        print("\n" + "=" * 65)
        print(f"  SESSION COMPLETE! Successfully captured {num_pairs} new pair(s).")
        print(f"  • Total pairs in dataset: {len(all_pairs)}")
        print(f"  • Clean Images  : {self.clean_dir}")
        print(f"  • Banded Images : {self.banded_dir}")
        print(f"  • Metadata Log  : {meta_path}")
        print("=" * 65 + "\n")


# ==============================================================================
# CLI Entry Point
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Sigma fp / fp L USB-C Banded & Clean Image Pair Capture Utility",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Dry-run test planning 10 pairs cycling across standard PWM speeds:
  python sigma_fp_capture.py --output-dir Datasets/train/DNG/paired --pairs 10 --dry-run

  # Live capture 30 pairs on tripod under stage PWM lighting:
  python sigma_fp_capture.py --output-dir Datasets/train/DNG/paired --pairs 30

  # Dim stage setup: base ISO 400 with interactive repositioning between pairs:
  python sigma_fp_capture.py --output-dir Datasets/train/DNG/paired --base-iso 400 --interactive --pairs 20

  # Burst capture: 3 banded shots per clean reference:
  python sigma_fp_capture.py --output-dir Datasets/train/DNG/paired --burst 3 --pairs 15
        """
    )

    # Output directory
    parser.add_argument("--output-dir", type=str, default="Datasets/train/DNG/paired",
                        help="Root directory for saving paired datasets (default: Datasets/train/DNG/paired)")

    # Exposure configuration
    parser.add_argument("--clean-shutter", type=str, default="1/8",
                        help="Clean exposure shutter speed (default: 1/8 to average out PWM cycles)")
    parser.add_argument("--base-iso", type=str, default="100",
                        help="Base ISO for the clean reference shot (default: 100)")
    parser.add_argument("--banded-shutters", type=str,
                        default="1/250,1/500,1/1000,1/2000,1/4000,1/8000",
                        help="Comma-separated list of fast shutter speeds to induce banding")
    parser.add_argument("--max-iso", type=int, default=102400,
                        help="Maximum ISO ceiling allowed for camera (default: 102400 for fp L)")

    # Session configuration
    parser.add_argument("--pairs", type=int, default=10,
                        help="Total number of clean/banded image pairs to capture (default: 10)")
    parser.add_argument("--burst", type=int, default=1,
                        help="Number of banded shots to capture per clean reference (default: 1)")
    parser.add_argument("--settle-ms", type=int, default=500,
                        help="Delay in milliseconds to let camera reconfigure and settle (default: 500)")
    parser.add_argument("--no-cycle", action="store_true",
                        help="Do not cycle through shutter speeds; use only the first banded speed")
    parser.add_argument("--interactive", action="store_true",
                        help="Wait for user confirmation (ENTER) between pairs to allow scene/angle repositioning")
    parser.add_argument("--prefix", type=str, default="SDIM_",
                        help="Filename prefix for captured images (default: SDIM_)")
    parser.add_argument("--start-idx", type=int, default=None,
                        help="Starting index number (default: auto-detect next available index)")
    parser.add_argument("--min-size-mb", type=float, default=40.0,
                        help="Minimum file size in MB for capture verification (default: 40.0)")

    # Hardware & simulation
    parser.add_argument("--dry-run", action="store_true",
                        help="Simulate execution without requiring a physical camera connection")
    parser.add_argument("--backend", type=str, choices=["gphoto2", "ptpy", "mock"], default="ptpy",
                        help="Camera communication backend (default: ptpy)")

    args = parser.parse_args()

    # Parse banded shutters list
    banded_list = [s.strip() for s in args.banded_shutters.split(",") if s.strip()]

    # Select controller
    if args.dry_run or args.backend == "mock":
        controller = MockCameraController()
    elif args.backend == "ptpy":
        controller = PTPyController(min_size_mb=args.min_size_mb)
    else:
        if not HAS_GPHOTO2:
            print("Notice: 'gphoto2' module is not found. Falling back to Mock Controller for simulation.")
            print("To capture with physical camera, install: pip install gphoto2\n")
            controller = MockCameraController()
        else:
            controller = GPhoto2Controller()

    try:
        controller.connect()
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

    try:
        session = CaptureSession(
            controller=controller,
            output_dir=args.output_dir,
            clean_shutter=args.clean_shutter,
            base_iso=args.base_iso,
            banded_shutters=banded_list,
            max_iso=args.max_iso,
            settle_ms=args.settle_ms,
            interactive=args.interactive,
            cycle_shutters=not args.no_cycle,
            burst=args.burst,
            dry_run=args.dry_run,
            prefix=args.prefix,
            start_idx=args.start_idx
        )
        session.run(num_pairs=args.pairs)
    finally:
        controller.close()


if __name__ == "__main__":
    main()
