"""
================================================================================
 Hyperspectral micro-PL mapping
   attocube AMC piezo stage  +  Andor SR500i spectrograph  +  iDus 420 CCD
================================================================================

At every (x, y) point of a raster scan the full CCD spectrum is recorded
(full vertical binning). The RAW spectral cube is saved together with a
measured dark frame, and a mu-PL map is produced by integrating the corrected
counts inside a chosen wavelength window (e.g. 720-780 nm).

WHY A CCD MAP NEEDS CORRECTIONS
-------------------------------
Unlike a photon-counting APD, every CCD readout carries a bias pedestal plus
dark charge. Summed over a 200-pixel window, a ~300 count/pixel pedestal adds
~60 000 counts to EVERY map point and crushes the contrast. Each spectrum is
therefore reduced in this order:

  1. raw - dark frame                  (bias + dark current)
  2.     - map-derived background      (used when no trustworthy dark exists)
  3.     cosmic-ray despike            (CCD artefact)
  4.     - sideband background fit     (optional: stray light / laser scatter)
  5.     / system response             (optional: grating x QE x optics)
  6.     integrate with fractional-pixel edge weights

Acquisition safeguards: baseline clamp, slowest (lowest-noise) readout,
per-point saturation flag, a throw-away frame to clear idle charge, encoder
position check, and a re-measurement of the first point to quantify drift.

HARDWARE LAYERS
---------------
  AMC.py       attocube AMC100/300    -> sample XY positioning
  pyAndorSDK2  (atmcd)                -> iDus 420 readout
  pylablib     ShamrockSpectrograph   -> SR500i grating / wavelength axis

The camera only returns counts per pixel; the pixel -> nm calibration comes
from the spectrograph once the detector geometry has been pushed into it. The
SR500i talks over the camera's I2C link, so the camera MUST be initialised
before the spectrograph is opened.

SHUTTER NOTE
------------
The iDus 420 has no internal shutter. SetShutter only drives an EXTERNAL TTL
shutter, and the SDK manual states that in Full Vertical Binning the shutter
is held open. The script therefore tests empirically whether "closed" really
blocks light, falls back to asking you to block the beam by hand, and
sanity-checks the resulting dark frame before using it.

USAGE
-----
    python PL_MAP_spectrometer_v3.py                             # run a scan
    python PL_MAP_spectrometer_v3.py --replot FILE.npz           # re-analyse
    python PL_MAP_spectrometer_v3.py --replot FILE.npz 730 770   # new window

Press Ctrl+C during a scan to stop early: the points measured so far are
still corrected, plotted and saved.

Requirements: numpy, scipy, matplotlib, pylablib, plus pyAndorSDK2 and AMC.py
(shipped with the Andor SDK2 and attocube software, same folder as this file).
================================================================================
"""

import argparse
import json
import os
import re
import time
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import binary_dilation, label, median_filter


# =============================================================================
#  1. USER CONFIGURATION
# =============================================================================

# --- stage --------------------------------------------------------------------
AMC_IP              = "192.168.1.1"   # attocube controller IP
AXIS_X              = 1               # AMC axis driving sample X
AXIS_Y              = 2               # AMC axis driving sample Y
POSITION_TOL_UM     = 0.05            # acceptable |encoder - setpoint|, um
SETTLE_TIME_S       = 0.10            # extra settling after each move, s

# --- CCD temperature ------------------------------------------------------------
TARGET_TEMP         = -85             # set point, deg C
POLL_INTERVAL_S     = 5               # temperature poll interval, s
MAX_WAIT_S          = 20 * 60         # give up waiting for STABILIZED after, s
TEMP_DRIFT_TOL_C    = 2.0             # warn if the CCD drifts this far mid-scan

# --- CCD readout ----------------------------------------------------------------
HS_SPEED_INDEX      = "slowest"       # "slowest" (lowest read noise), an int, or None
PREAMP_GAIN_INDEX   = None            # None = leave unchanged (max dynamic range)
USE_BASELINE_CLAMP  = True            # keeps the bias pedestal stable over the scan
ACQ_TIMEOUT_MARGIN_S = 10.0           # extra time allowed per acquisition, s
SATURATION_FRACTION = 0.995           # fraction of full scale counted as saturated

# --- spectrograph ---------------------------------------------------------------
SPECTROGRAPH_INDEX  = 0
ANDOR_SHAMROCK_DLL_DIR = None         # e.g. r"C:\Program Files\Andor SOLIS"

# --- dark frame and shutter -----------------------------------------------------
N_DARK_FRAMES       = 10              # averaged; 10 makes dark noise negligible
MAX_DARK_ATTEMPTS   = 3               # retries if the dark looks contaminated
EXTERNAL_SHUTTER_TTL_TYPE = 1         # 0 = TTL low opens, 1 = TTL high opens
SHUTTER_OPEN_MS     = 50
SHUTTER_CLOSE_MS    = 50
SHUTTER_OPEN, SHUTTER_CLOSED = 1, 2   # SetShutter modes

# --- corrections ----------------------------------------------------------------
N_ACCUMULATIONS     = 1               # >1 enables Andor's hardware cosmic-ray filter
SOFTWARE_DESPIKE    = True
DESPIKE_SIGMA       = 6.0             # threshold above local median, in noise units
DESPIKE_MIN_SCALE   = 2.0             # absolute noise floor for the despike, counts
# The sideband fit is only valid when the window leaves genuinely signal-free
# baseline on the detector. With a 600 l/mm grating this CCD spans ~81 nm, so
# a 60 nm window leaves ~10 nm slivers full of broad emission. OFF by default;
# integrate_window() also refuses it when the window covers >60 % of the CCD.
SUBTRACT_SIDEBAND_BACKGROUND = False
SIDEBAND_MAX_COVERAGE = 0.6
DRIFT_WARN_PERCENT  = 10.0            # warn if the first point changes by more

# Optional system spectral-response file: two columns (wavelength_nm, relative
# response, peak normalised to 1) from a calibrated lamp. None = skip.
SYSTEM_RESPONSE_FILE = None

# --- output ---------------------------------------------------------------------
SAVE_FOLDER         = r"C:\Student Folders\Iftekhar\Sep 2026\uPL Maps"
FIGURE_DPI          = 600
SHUTDOWN_CAMERA_AT_END = False        # False keeps the cooler regulating

# --- defaults offered at the prompts --------------------------------------------
DEFAULT_X_RANGE     = (-4.0, 4.0)     # um
DEFAULT_Y_RANGE     = (-4.0, 4.0)     # um
DEFAULT_NPTS        = (21, 21)
DEFAULT_EXPOSURE_S  = 1.0
DEFAULT_WL_WINDOW   = (720.0, 780.0)  # nm

# (key saved in the metadata, prompt shown to the user)
SAMPLE_FIELDS = [
    ("nw_diameter",    "NW diameter"),
    ("laser_power_uW", "Laser power (uW)"),
    ("focus",          "Focus level"),
    ("filter",         "Filter used"),
    ("note",           "Note"),
]


# =============================================================================
#  2. CONSOLE HELPERS
# =============================================================================

def banner(title, char="-"):
    line = char * 70
    print(f"\n{line}\n {title}\n{line}")


def _ask(prompt, default, cast, minimum=None):
    """Prompt until the answer converts with `cast`. Enter keeps the default."""
    while True:
        text = input(f"{prompt} [{default}]: ").strip()
        if text == "":
            return default
        try:
            value = cast(text)
        except ValueError:
            print(f"  '{text}' is not a valid {cast.__name__}, please try again.")
            continue
        if minimum is not None and value < minimum:
            print(f"  must be at least {minimum}, please try again.")
            continue
        return value


def ask_float(prompt, default, minimum=None):
    return _ask(prompt, default, float, minimum)


def ask_int(prompt, default, minimum=None):
    return _ask(prompt, default, int, minimum)


def ask_str(prompt, default=""):
    return _ask(prompt, default, str)


def ask_yes(prompt, default=True):
    hint = "Y/n" if default else "y/N"
    while True:
        text = input(f"{prompt} ({hint}): ").strip().lower()
        if text == "":
            return default
        if text in ("y", "yes"):
            return True
        if text in ("n", "no"):
            return False
        print("  please answer y or n.")


def ask_window(default):
    """Ask for an integration window; always returns (low, high)."""
    while True:
        lo = ask_float("Window start (nm)", float(default[0]))
        hi = ask_float("Window end   (nm)", float(default[1]))
        if lo != hi:
            return (min(lo, hi), max(lo, hi))
        print("  start and end must differ.")


def safe_filename(*parts):
    """Join non-empty parts with '_' and strip characters Windows rejects."""
    text = "_".join(str(p) for p in parts if str(p).strip())
    return re.sub(r'[<>:"/\\|?*\s]+', "-", text)


def format_info(info):
    return ", ".join(f"{k}={v}" for k, v in info.items())


# =============================================================================
#  3. STAGE  (attocube AMC)
# =============================================================================

class AMCAxis:
    """One positioner axis. Python side works in um; the AMC API works in nm."""

    def __init__(self, dev, axis_id):
        self.dev = dev
        self.axis_id = axis_id

    def enable(self):
        self.dev.control.setControlOutput(self.axis_id, True)

    def disable(self):
        self.dev.control.setControlOutput(self.axis_id, False)

    def move_abs(self, pos_um, timeout_s=5.0):
        """Move to `pos_um` and block until the axis is in its target window.

        Waiting on getStatusTargetRange (rather than a fixed sleep) matters:
        a spectrum recorded while the piezo is still creeping smears the map.
        """
        self.dev.move.setControlTargetPosition(self.axis_id, int(round(pos_um * 1e3)))
        self.dev.control.setControlMove(self.axis_id, True)
        t0 = time.perf_counter()
        while not self.dev.status.getStatusTargetRange(self.axis_id):
            if time.perf_counter() - t0 > timeout_s:
                print(f"  [warn] axis {self.axis_id} not in target range "
                      f"after {timeout_s:.1f} s; continuing")
                return False
            time.sleep(0.01)
        return True

    def get_pos(self):
        """Encoder position in um."""
        return self.dev.move.getPosition(self.axis_id) / 1e3


def connect_stage():
    """Connect to the AMC and enable both axes. Returns (device, (x, y))."""
    from AMC import Device
    amc = Device(AMC_IP)
    amc.connect()
    stage = (AMCAxis(amc, AXIS_X), AMCAxis(amc, AXIS_Y))
    for axis in stage:
        axis.enable()
    print(f"AMC connected at {AMC_IP}; axes {AXIS_X} (X) and {AXIS_Y} (Y) enabled.")
    print(f"Current position: x={stage[0].get_pos():.3f} um, "
          f"y={stage[1].get_pos():.3f} um")
    return amc, stage


def move_stage(stage, x, y, settle_time=SETTLE_TIME_S):
    """Move both axes, settle, and return the encoder position (or None)."""
    stage[0].move_abs(x)
    stage[1].move_abs(y)
    time.sleep(settle_time)
    try:
        return stage[0].get_pos(), stage[1].get_pos()
    except Exception:
        return None


# =============================================================================
#  4. CAMERA  (Andor iDus via pyAndorSDK2)
# =============================================================================

class Camera:
    """Thin wrapper around pyAndorSDK2 for single FVB spectra.

    Keeps the SDK handle, the return-code table and the acquisition settings
    together, so the rest of the script only calls cam.acquire() etc.
    """

    def __init__(self):
        from pyAndorSDK2 import atmcd, atmcd_codes, atmcd_errors
        self.sdk = atmcd()
        self.modes = atmcd_codes                # acquisition / read / trigger enums
        self.err = atmcd_errors.Error_Codes     # DRV_* return codes
        self.x_pixels = None
        self.full_scale = 65535
        self.n_accum = 1
        self.exposure_s = DEFAULT_EXPOSURE_S
        self.cycle_s = DEFAULT_EXPOSURE_S
        self.start_temperature = None

    # --- small utilities -----------------------------------------------------
    def ok(self, ret):
        return ret == self.err.DRV_SUCCESS

    def _report(self, label, ret):
        """Print an SDK call's result in words and pass the code through."""
        status = "ok" if self.ok(ret) else f"FAILED (code {ret})"
        print(f"  {label:<44} {status}")
        return ret

    @property
    def saturation_level(self):
        # In ACCUMULATE mode the returned data is the SUM of n scans, so the
        # ceiling scales with n. Using the single-scan full scale would flag
        # perfectly good points as saturated.
        return SATURATION_FRACTION * self.full_scale * self.n_accum

    def temperature(self):
        try:
            return self.sdk.GetTemperature()[1]
        except Exception:
            return None

    # --- set-up --------------------------------------------------------------
    def initialise(self, target_temp=TARGET_TEMP):
        """Initialise, latch the cooler on, wait for STABILIZED, read geometry."""
        ret = self.sdk.Initialize("")
        if not self.ok(ret):
            raise RuntimeError(f"CCD initialisation failed (code {ret}).")
        ret, serial = self.sdk.GetCameraSerialNumber()
        if self.ok(ret):
            print(f"CCD serial number: {serial}")

        # Cooler mode 1 keeps the sensor cold even after ShutDown().
        self._report("SetCoolerMode(1)", self.sdk.SetCoolerMode(1))
        self._report("CoolerON", self.sdk.CoolerON())
        self._report(f"SetTemperature({target_temp} C)",
                     self.sdk.SetTemperature(target_temp))
        self.wait_for_temperature(target_temp)

        ret, self.x_pixels, y_pixels = self.sdk.GetDetector()
        print(f"Detector: {self.x_pixels} x {y_pixels} pixels")

    def wait_for_temperature(self, target_temp):
        """Wait for STABILIZED, not merely 'cold enough'.

        Dark current roughly doubles every ~6-7 C, so a scan started before
        the sensor settles has a drifting pedestal no single dark can correct.
        """
        names = {
            self.err.DRV_TEMP_STABILIZED:     "STABILIZED",
            self.err.DRV_TEMP_NOT_REACHED:    "NOT REACHED",
            self.err.DRV_TEMP_NOT_STABILIZED: "NOT STABILIZED",
            self.err.DRV_TEMP_DRIFT:          "DRIFT",
            self.err.DRV_TEMP_OFF:            "OFF",
        }
        print(f"Waiting for the CCD to STABILIZE at {target_temp} C ...")
        t0 = time.time()
        while True:
            ret, temp = self.sdk.GetTemperature()
            print(f"  {temp} C  ({names.get(ret, ret)})")
            if ret == self.err.DRV_TEMP_STABILIZED:
                break
            if time.time() - t0 > MAX_WAIT_S:
                print(f"  [warn] not STABILIZED after {MAX_WAIT_S} s. "
                      f"Dark subtraction may be imperfect.")
                break
            time.sleep(POLL_INTERVAL_S)
        self.start_temperature = temp
        return temp

    def configure_readout(self):
        """Choose the low-noise readout and read the A/D full scale.

        Returns a dict of what was set (it goes into the saved metadata).
        """
        sdk, info = self.sdk, {}

        # A/D bit depth -> full scale (needed for the saturation test)
        try:
            ret, n_ad = sdk.GetNumberADChannels()
            sdk.SetADChannel(0)
            ret, depth = sdk.GetBitDepth(0)
            if self.ok(ret):
                self.full_scale = 2 ** depth - 1
                info["bit_depth"] = depth
                print(f"  A/D channels: {n_ad}, bit depth {depth} "
                      f"(full scale {self.full_scale})")
        except Exception as e:
            print(f"  [warn] could not read bit depth ({e}); "
                  f"assuming {self.full_scale}")
        info["full_scale"] = self.full_scale

        # Horizontal shift speed. For 1 s exposures readout time is negligible,
        # so there is no reason to pay the read-noise penalty of a fast speed.
        # The slowest speed is picked by value, not by assuming a list order.
        if HS_SPEED_INDEX is not None:
            try:
                ret, n_hs = sdk.GetNumberHSSpeeds(0, 0)
                speeds = [sdk.GetHSSpeed(0, 0, i)[1] for i in range(n_hs)]
                print("  HS speeds (MHz): "
                      + ", ".join(f"{i}:{s:g}" for i, s in enumerate(speeds)))
                idx = (int(np.argmin(speeds)) if HS_SPEED_INDEX == "slowest"
                       else int(HS_SPEED_INDEX))
                self._report(f"SetHSSpeed(0, {idx}) -> {speeds[idx]:g} MHz",
                             sdk.SetHSSpeed(0, idx))
                info["hs_speed_MHz"] = speeds[idx]
            except Exception as e:
                print(f"  [warn] HS speed selection failed ({e}); leaving default")

        # Vertical shift speed
        try:
            ret, vs_idx, vs_speed = sdk.GetFastestRecommendedVSSpeed()
            if self.ok(ret):
                self._report(f"SetVSSpeed({vs_idx}) -> {vs_speed:g} us/pixel",
                             sdk.SetVSSpeed(vs_idx))
                info["vs_speed_us"] = vs_speed
        except Exception as e:
            print(f"  [warn] VS speed selection failed ({e}); leaving default")

        # Pre-amp gain
        try:
            ret, n_pa = sdk.GetNumberPreAmpGains()
            gains = [sdk.GetPreAmpGain(i)[1] for i in range(n_pa)]
            print("  Pre-amp gains: "
                  + ", ".join(f"{i}:x{g:g}" for i, g in enumerate(gains)))
            if PREAMP_GAIN_INDEX is not None:
                self._report(f"SetPreAmpGain({PREAMP_GAIN_INDEX})",
                             sdk.SetPreAmpGain(int(PREAMP_GAIN_INDEX)))
                info["preamp_gain"] = gains[int(PREAMP_GAIN_INDEX)]
        except Exception as e:
            print(f"  [warn] pre-amp gain query failed ({e})")

        # Baseline clamp: without it the pedestal drifts, and a dark taken at
        # the start stops describing frames taken 20 minutes later.
        if USE_BASELINE_CLAMP:
            try:
                ok = self.ok(self._report("SetBaselineClamp(1)",
                                          sdk.SetBaselineClamp(1)))
                info["baseline_clamp"] = ok
                if not ok:
                    print("  [WARNING] baseline clamp NOT enabled: the pedestal "
                          "can drift over a long scan. Keep scans short or "
                          "re-measure the dark.")
            except Exception as e:
                print(f"  [WARNING] baseline clamp not available ({e})")
        return info

    def configure_acquisition(self, exposure_s, n_accum=N_ACCUMULATIONS):
        """Single scan (or accumulate), full vertical binning, internal trigger.

        Returns the exposure the camera actually applied (it quantises it).
        """
        sdk, modes = self.sdk, self.modes
        print("Configuring acquisition ...")
        if n_accum > 1:
            self._report("SetAcquisitionMode(ACCUMULATE)",
                         sdk.SetAcquisitionMode(modes.Acquisition_Mode.ACCUMULATE))
            self._report(f"SetNumberAccumulations({n_accum})",
                         sdk.SetNumberAccumulations(n_accum))
            self._report("SetAccumulationCycleTime(0)",
                         sdk.SetAccumulationCycleTime(0))
            # The cosmic-ray filter compares scans within an accumulation,
            # so it is meaningless for a single scan.
            try:
                self._report("SetFilterMode(2) [cosmic-ray filter]",
                             sdk.SetFilterMode(2))
            except Exception as e:
                print(f"  [warn] cosmic-ray filter unavailable ({e})")
        else:
            self._report("SetAcquisitionMode(SINGLE_SCAN)",
                         sdk.SetAcquisitionMode(modes.Acquisition_Mode.SINGLE_SCAN))

        self._report("SetReadMode(FULL_VERTICAL_BINNING)",
                     sdk.SetReadMode(modes.Read_Mode.FULL_VERTICAL_BINNING))
        self._report("SetTriggerMode(INTERNAL)",
                     sdk.SetTriggerMode(modes.Trigger_Mode.INTERNAL))
        self._report(f"SetExposureTime({exposure_s})", sdk.SetExposureTime(exposure_s))

        self.n_accum = n_accum
        self.exposure_s = self.cycle_s = exposure_s
        try:
            ret, exp, acc, kin = sdk.GetAcquisitionTimings()
            self.exposure_s = exp
            self.cycle_s = max(exp, acc)
            print(f"  Actual exposure {exp:.4f} s | accumulate cycle {acc:.4f} s "
                  f"| kinetic {kin:.4f} s")
            if abs(exp - exposure_s) > 0.01 * max(exposure_s, 1e-9):
                print(f"  [note] camera quantised {exposure_s} s -> {exp:.4f} s")
        except Exception:
            pass
        return self.exposure_s

    # --- acquisition ---------------------------------------------------------
    def acquire(self):
        """Take one FVB spectrum (summed over accumulations) as float64.

        Waits with a timeout: a camera error no longer hangs the script forever.
        """
        ret = self.sdk.StartAcquisition()
        if not self.ok(ret):
            raise RuntimeError(f"StartAcquisition failed (code {ret})")
        deadline = time.time() + self.n_accum * self.cycle_s + ACQ_TIMEOUT_MARGIN_S
        while True:
            remaining_ms = int(1000 * (deadline - time.time()))
            if remaining_ms <= 0:
                self.abort()
                raise TimeoutError("camera did not finish the acquisition in time")
            if self.ok(self.sdk.WaitForAcquisitionTimeOut(remaining_ms)):
                break
        ret, data = self.sdk.GetAcquiredData(self.x_pixels)
        if not self.ok(ret):
            raise RuntimeError(f"GetAcquiredData failed (code {ret})")
        return np.asarray(data, dtype=np.float64)

    def abort(self):
        try:
            self.sdk.AbortAcquisition()
        except Exception:
            pass

    def set_shutter(self, mode):
        """Drive the EXTERNAL TTL shutter. True if the command was accepted."""
        try:
            ret = self.sdk.SetShutter(EXTERNAL_SHUTTER_TTL_TYPE, mode,
                                      SHUTTER_CLOSE_MS, SHUTTER_OPEN_MS)
            return self.ok(ret)
        except Exception:
            return False

    def shutdown(self):
        self._report("ShutDown", self.sdk.ShutDown())


# =============================================================================
#  5. SPECTROGRAPH  (SR500i via pylablib)
# =============================================================================

def read_wavelength_axis(cam, center_nm=None):
    """Open the SR500i, optionally move the grating, return (nm axis, metadata)."""
    import pylablib as pll
    if ANDOR_SHAMROCK_DLL_DIR:
        pll.par["devices/dlls/andor_shamrock"] = ANDOR_SHAMROCK_DLL_DIR
    from pylablib.devices import Andor as sham

    n_specs = sham.get_shamrock_spectrographs_number()
    print(f"Found {n_specs} spectrograph(s): {sham.list_shamrock_spectrographs()}")
    if n_specs < 1:
        raise RuntimeError("No spectrograph found by atspectrograph.dll.")

    spec = sham.ShamrockSpectrograph(idx=SPECTROGRAPH_INDEX)
    meta = {}
    try:
        meta["grating"] = spec.get_grating()
        print(f"Current grating: {meta['grating']}")
        try:
            meta["grating_info"] = str(spec.get_grating_info(meta["grating"]))
            print(f"  Grating info: {meta['grating_info']}")
        except Exception:
            pass

        if center_nm is not None:
            print(f"Moving grating to centre {center_nm:.2f} nm ...")
            spec.set_wavelength(center_nm * 1e-9)        # API works in metres
            if hasattr(spec, "wait_for_status"):
                spec.wait_for_status()
            time.sleep(1.0)   # let the grating settle before reading calibration

        meta["center_wavelength_nm"] = round(float(spec.get_wavelength() * 1e9), 3)
        print(f"Centre wavelength: {meta['center_wavelength_nm']:.3f} nm")

        try:
            meta["input_slit_um"] = round(float(spec.get_slit_width("input_side")) * 1e6, 1)
            print(f"  Input slit: {meta['input_slit_um']} um")
        except Exception:
            pass

        # Push the detector geometry in so the calibration can be computed.
        ret, px_w_um, px_h_um = cam.sdk.GetPixelSize()
        print(f"Pixel size: {px_w_um} x {px_h_um} um")
        spec.set_pixel_width(px_w_um * 1e-6)
        spec.set_number_pixels(cam.x_pixels)
        meta["pixel_size_um"] = float(px_w_um)

        wavelength_nm = np.asarray(spec.get_calibration()) * 1e9
    finally:
        spec.close()

    disp = float(np.abs(np.gradient(wavelength_nm)).mean())
    meta["mean_dispersion_nm_per_px"] = round(disp, 5)
    print(f"Wavelength axis: {len(wavelength_nm)} points, "
          f"{wavelength_nm.min():.3f} - {wavelength_nm.max():.3f} nm "
          f"({disp:.4f} nm/pixel)")
    if not np.all(np.diff(wavelength_nm) > 0):
        # All analysis below is order-independent, so the axis is kept as
        # delivered (flipping it would also require flipping every spectrum).
        print("[note] wavelength axis is descending; kept in detector order.")
    return wavelength_nm, meta


def window_on_detector(window, wavelength_nm):
    """Warn (and ask) if the integration window runs off the detector."""
    lo, hi = window
    wl_lo, wl_hi = float(np.min(wavelength_nm)), float(np.max(wavelength_nm))
    if hi <= wl_lo or lo >= wl_hi:
        print(f"[ERROR] window {lo}-{hi} nm does not overlap the detector "
              f"({wl_lo:.1f}-{wl_hi:.1f} nm). Move the grating and try again.")
        return False
    if lo < wl_lo or hi > wl_hi:
        print(f"[WARNING] window {lo}-{hi} nm is only partly on the detector "
              f"({wl_lo:.1f}-{wl_hi:.1f} nm); only the overlap will be integrated.")
        return ask_yes("Continue anyway?", default=False)
    return True


# =============================================================================
#  6. DARK FRAME
# =============================================================================

def verify_shutter(cam):
    """Prove the external shutter blocks light instead of trusting DRV_SUCCESS.

    SetShutter reports success whenever the command is accepted. In FVB the
    Andor manual says the shutter is held open, and inverted TTL polarity
    makes "closed" physically OPEN it. The only trustworthy test: close,
    measure, open, measure, and require the closed frame to be darker.
    """
    if not cam.set_shutter(SHUTTER_CLOSED):
        return False
    time.sleep(0.6)
    closed = cam.acquire()
    if not cam.set_shutter(SHUTTER_OPEN):
        return False
    time.sleep(0.6)
    opened = cam.acquire()

    # Compare the DIFFERENCE frame against its own noise: the bias pedestal
    # dominates the totals, so a threshold on totals would reject a good shutter.
    diff = opened - closed
    sigma = 1.4826 * np.median(np.abs(np.diff(diff))) / np.sqrt(2.0)
    excess = float(np.sum(diff))
    threshold = 5.0 * max(sigma, 1.0) * np.sqrt(diff.size)
    print(f"  light removed by closing = {excess:.0f} counts "
          f"(detection threshold {threshold:.0f})")
    if excess > threshold:
        print("  -> shutter verified: it blocks light.")
        return True
    print("  -> shutter NOT verified (FVB holds it open, inverted TTL, no "
          "shutter wired, or no light reaching the CCD).")
    return False


def assess_dark(dark_mean, dark_std, reference=None):
    """Print dark-frame statistics and return a list of reasons it looks bad.

    A dark that still contains light is worse than no dark: it subtracts real
    signal from every map point.
    """
    med = np.median(dark_mean)
    mad = 1.4826 * np.median(np.abs(dark_mean - med))
    print(f"  Dark level: median {med:.1f} counts, pixel spread {mad:.2f}, "
          f"single-frame noise {dark_std.mean():.2f} counts RMS")
    problems = []

    # (a) Decisive test: compare with a frame taken WITH light. Broad emission
    # (e.g. a GaN defect band) fills the detector, so it cannot be spotted by
    # looking for peaks within the dark itself.
    if reference is not None:
        ratio = float(np.sum(dark_mean)) / max(float(np.sum(reference)), 1.0)
        print(f"  Dark / illuminated total = {ratio:.3f}")
        if ratio > 0.9:
            problems.append(f"the dark carries {100 * ratio:.0f} % of the counts "
                            f"of an illuminated frame -- light still reaches the CCD")

    # (b) narrow structure (sharp lines)
    n_hot = int(((dark_mean - med) / max(mad, 1.0) > 10).sum())
    if n_hot > 20:
        problems.append(f"{n_hot} pixels sit >10 sigma above the dark median")

    # (c) a smooth slope across the detector looks like a spectrum, not a dark
    k = max(len(dark_mean) // 16, 4)
    swing = abs(np.median(dark_mean[-k:]) - np.median(dark_mean[:k]))
    if swing > 20 * max(mad, 1.0):
        problems.append(f"the dark varies smoothly by {swing:.0f} counts "
                        f"across the detector")
    return problems


def take_dark_frame(cam, reference=None, n_frames=N_DARK_FRAMES, interactive=True):
    """Measure the bias + dark pedestal at the working exposure.

    Returns (dark_mean, dark_std, method); (None, None, reason) if skipped.
    Tries the external shutter first, then manual blocking; a contaminated
    dark can be retried up to MAX_DARK_ATTEMPTS times.
    """
    banner("Dark / background frame")
    print("Testing whether the external shutter blocks light ...")
    method = "external_shutter" if verify_shutter(cam) else "manual_block"

    if method == "manual_block":
        if not interactive:
            print("[warn] non-interactive and no working shutter: no dark frame.")
            return None, None, "skipped"
        if not ask_yes("Block the excitation by hand and take a dark frame?", True):
            print("[warn] no dark frame; the map background will be estimated "
                  "from the map itself.")
            return None, None, "skipped"

    for attempt in range(1, MAX_DARK_ATTEMPTS + 1):
        # --- block the light ---------------------------------------------------
        if method == "external_shutter":
            cam.set_shutter(SHUTTER_CLOSED)
            time.sleep(0.5)
        else:
            input("  Block the laser / close the beam path, then press Enter ...")

        # --- measure ------------------------------------------------------------
        print(f"Acquiring {n_frames} dark frames (attempt {attempt}) ...")
        frames = []
        for i in range(n_frames):
            frames.append(cam.acquire())
            print(f"  dark {i + 1}/{n_frames}  mean={frames[-1].mean():.1f} counts")
        frames = np.array(frames)
        dark_mean = frames.mean(axis=0)
        dark_std = (frames.std(axis=0, ddof=1) if n_frames > 1
                    else np.zeros_like(dark_mean))

        # --- check --------------------------------------------------------------
        problems = assess_dark(dark_mean, dark_std, reference)
        accept = not problems
        if problems:
            print("  [WARNING] this dark frame looks contaminated:")
            for p in problems:
                print(f"    - {p}")
            accept = not interactive or ask_yes("  Use it anyway?", default=False)
        else:
            print("  Dark frame looks clean.")

        # --- restore the light / decide -----------------------------------------
        if accept or attempt == MAX_DARK_ATTEMPTS:
            if method == "external_shutter":
                cam.set_shutter(SHUTTER_OPEN)
                time.sleep(0.5)
                print("External shutter re-opened.")
            else:
                input("  Un-block the laser / restore the beam path, then press Enter ...")
            if accept:
                return dark_mean, dark_std, method
            print("[warn] no usable dark after "
                  f"{MAX_DARK_ATTEMPTS} attempts; the map background will be "
                  f"estimated from the map itself.")
            return None, None, "rejected"

        # Retry. A shutter that "passed" but still leaks is replaced by hand.
        if method == "external_shutter":
            cam.set_shutter(SHUTTER_OPEN)
            method = "manual_block"
            print("  Switching to manual blocking for the next attempt.")


def dark_at_first_point(cam, stage, first_xy):
    """Park on the first scan point, take a lit reference, then the dark.

    The stage is moved first so the dark is never taken wherever the stage
    was parked last session (possibly right on a bright emitter), and so the
    reference frame for the shutter test resembles what the scan will see.
    """
    move_stage(stage, *first_xy, settle_time=0.3)
    print("\nTaking an illuminated reference frame ...")
    reference = cam.acquire()
    print(f"  reference total: {reference.sum():.0f} counts")
    return take_dark_frame(cam, reference=reference)


# =============================================================================
#  7. ANALYSIS  (pure numpy; no hardware needed)
# =============================================================================

def estimate_background_spectrum(cube, percentile=10.0):
    """Background spectrum from the map itself.

    For each CCD pixel, a low percentile across all map points traces the
    non-emitting background (bias, dark current, uniform stray light). Valid
    when emitters occupy a minority of the field.
    """
    flat = cube.reshape(-1, cube.shape[-1])
    good = np.all(np.isfinite(flat), axis=1)
    if not good.any():
        return np.zeros(cube.shape[-1])
    return np.percentile(flat[good], percentile, axis=0)


def _local_noise(arr, window=101):
    """Robust local noise sigma along the last axis, from second differences.

    MAD(spectrum - running median) is biased ~30 % low because the median
    filter returns the centre sample itself about 1/k of the time. The second
    difference cancels any locally linear trend, and for white noise its
    absolute median is 0.6745 * sqrt(6) * sigma, so a rolling median of |d2|
    tracks the true local noise (including extra shot noise under a line).
    """
    a = np.asarray(arr, dtype=float)
    d2 = np.abs(a[..., :-2] - 2 * a[..., 1:-1] + a[..., 2:]) / np.sqrt(6.0)
    d2 = np.concatenate([d2[..., :1], d2, d2[..., -1:]], axis=-1)   # re-align
    size = [1] * a.ndim
    size[-1] = window
    return 1.4826 * median_filter(d2, size=tuple(size), mode="nearest")


def _interp_replace(spectrum, bad):
    """Replace flagged pixels by linear interpolation from clean neighbours."""
    out = np.asarray(spectrum, dtype=float).copy()
    idx = np.arange(out.size)
    good = ~bad
    if good.sum() >= 2:
        out[bad] = np.interp(idx[bad], idx[good], out[good])
    return out


def despike_spectrum(spectrum, sigma=DESPIKE_SIGMA, width=5,
                     max_spike_width=2, local_scale_window=101):
    """Remove cosmic rays from ONE spectrum using spectral shape only.

    Fallback for maps too small for despike_cube(). Points far above a running
    median, in runs no wider than `max_spike_width`, are interpolated over.
    LIMITATION: a real line only ~2 px wide looks identical to a cosmic ray.
    Returns (cleaned_spectrum, n_pixels_replaced).
    """
    spectrum = np.asarray(spectrum, dtype=float)
    resid = spectrum - median_filter(spectrum, size=width, mode="nearest")
    scale = np.maximum(_local_noise(spectrum, local_scale_window), DESPIKE_MIN_SCALE)

    bad = resid > sigma * scale
    if bad.any():
        labels, n = label(bad)
        for i in range(1, n + 1):
            run = labels == i
            if run.sum() > max_spike_width:
                bad[run] = False
    if not bad.any():
        return spectrum, 0
    return _interp_replace(spectrum, bad), int(bad.sum())


def despike_cube(cube, sigma=DESPIKE_SIGMA, width=5, max_spike_width=2,
                 local_scale_window=101, verbose=True):
    """Cosmic-ray removal that uses the whole map.

    Discriminator: a real line appears at the SAME wavelength in many map
    points; a cosmic ray hits one readout at one point and never repeats.
    Excursions that recur at a wavelength in >= 5 % of points are protected.

    CAVEAT: emission confined to a handful of points (a single quantum emitter)
    cannot be separated from a cosmic ray this way. Flags concentrated on one
    point are reported, and the RAW cube is always saved. For a definitive
    answer use N_ACCUMULATIONS >= 2 (Andor's hardware filter).
    Returns (cleaned_cube, n_flagged, mask).
    """
    work = np.asarray(cube, dtype=float)
    ny, nx, _ = work.shape
    finite = np.all(np.isfinite(work), axis=2)
    n_points = int(finite.sum())

    if n_points < 5:        # too few spectra for a spatial comparison
        out, total = work.copy(), 0
        for iy, ix in zip(*np.nonzero(finite)):
            out[iy, ix], n = despike_spectrum(work[iy, ix], sigma, width,
                                              max_spike_width, local_scale_window)
            total += n
        return out, total, None

    # 1. residual of each spectrum from its own running median, normalised by
    #    its own local noise so bright and dim points are on the same footing
    resid = work - median_filter(work, size=(1, 1, width), mode="nearest")
    scale = np.maximum(_local_noise(work, local_scale_window), DESPIKE_MIN_SCALE)
    candidate = (resid / scale > sigma) & finite[:, :, None]

    # 2. recurrence test: protect wavelengths (and their wings) that are
    #    excursions in many map points -- those are real spectral features
    feature = candidate.sum(axis=(0, 1)) >= max(3, int(np.ceil(0.05 * n_points)))
    if feature.any():
        feature = binary_dilation(feature, np.ones(5, dtype=bool))
    bad = candidate & ~feature[None, None, :]

    # 3. a cosmic ray is narrow along the wavelength axis
    if bad.any():
        structure = np.zeros((3, 3, 3), dtype=int)
        structure[1, 1, :] = 1                     # connect along wavelength only
        labels, n = label(bad, structure=structure)
        if n:
            sizes = np.bincount(labels.ravel())
            too_wide = np.nonzero(sizes > max_spike_width)[0]
            too_wide = too_wide[too_wide != 0]
            if too_wide.size:
                bad &= ~np.isin(labels, too_wide)

    n_flagged = int(bad.sum())
    out = work.copy()
    if n_flagged:
        for iy, ix in zip(*np.nonzero(bad.any(axis=2))):
            out[iy, ix] = _interp_replace(work[iy, ix], bad[iy, ix])
        if verbose:
            counts = bad.sum(axis=2)
            print(f"  despike: {n_flagged} pixels flagged across "
                  f"{int((counts > 0).sum())} of {n_points} map points")
            worst = int(counts.max())
            if worst > 0.25 * n_flagged and n_flagged > 8:
                iy, ix = np.unravel_index(counts.argmax(), counts.shape)
                print(f"  [WARNING] {worst} of {n_flagged} flags sit on map point "
                      f"({iy}, {ix}). If it holds a real narrow emitter it is "
                      f"being clipped -- re-integrate with despike off to check.")
    return out, n_flagged, bad


def load_system_response(path, wavelength_nm):
    """Interpolate a measured instrument-response curve onto the CCD axis."""
    if not path:
        return None
    if not os.path.exists(path):
        print(f"[warn] system response file not found: {path}")
        return None
    data = np.loadtxt(path)
    data = data[np.argsort(data[:, 0])]           # np.interp needs ascending x
    resp = np.interp(wavelength_nm, data[:, 0], data[:, 1], left=np.nan, right=np.nan)
    n_missing = int(np.isnan(resp).sum())
    if n_missing:
        print(f"[warn] response file does not cover {n_missing} CCD pixels; "
              f"they are excluded from integration.")
    print(f"Loaded system response from {path}")
    return resp


def pixel_weights(wavelength_nm, wl_min, wl_max):
    """Fractional overlap of each pixel's wavelength bin with the window.

    Weighting the edge pixels by their overlap removes the jump that whole-
    pixel sums show as the window edge crosses a pixel boundary.
    """
    wl = np.asarray(wavelength_nm, dtype=float)
    mid = 0.5 * (wl[1:] + wl[:-1])                        # bin edges between pixels
    edges = np.concatenate(([2 * wl[0] - mid[0]], mid, [2 * wl[-1] - mid[-1]]))
    lo = np.minimum(edges[:-1], edges[1:])
    hi = np.maximum(edges[:-1], edges[1:])
    overlap = np.clip(np.minimum(hi, wl_max) - np.maximum(lo, wl_min), 0, None)
    widths = hi - lo
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(widths > 0, overlap / widths, 0.0)


def integrate_window(cube, wavelength_nm, wl_min, wl_max, dark=None,
                     auto_background=False, auto_percentile=10.0,
                     despike=False, sidebands=False, sideband_nm=10.0,
                     response=None, warn=True):
    """Integrate each spectrum over [wl_min, wl_max] with the chosen corrections.

    Order follows the physics: additive detector offsets -> despike ->
    additive stray light -> multiplicative throughput -> weighted sum.

    The sideband background is a straight line through two bands just outside
    the window, which follows a sloping stray-light continuum.

    Returns (integrated_map, info, background) where `background` is the
    per-pixel spectrum removed by the dark / auto-background steps.
    """
    work = np.asarray(cube, dtype=np.float64)
    background = np.zeros(work.shape[-1])
    info = {}

    w = pixel_weights(wavelength_nm, wl_min, wl_max)
    if not (w > 0).any():
        raise ValueError(f"No CCD pixel falls inside {wl_min}-{wl_max} nm; the "
                         f"detector covers {np.min(wavelength_nm):.2f}-"
                         f"{np.max(wavelength_nm):.2f} nm.")
    info["effective_pixels"] = round(float(w.sum()), 2)

    # 1. dark frame
    if dark is not None:
        background = background + dark
        work = work - dark
        info["dark_subtracted"] = True

    # 2. background from the map itself
    if auto_background:
        bg = estimate_background_spectrum(work, auto_percentile)
        background = background + bg
        work = work - bg
        info["auto_background_percentile"] = auto_percentile

    # 3. cosmic rays
    if despike:
        work, info["spikes_removed"], _ = despike_cube(work)

    # 4. sideband background -- refused when the window covers most of the
    #    detector, because the sidebands then contain signal and the fit
    #    subtracts the emission itself.
    if sidebands:
        span = float(np.max(wavelength_nm) - np.min(wavelength_nm))
        coverage = (wl_max - wl_min) / span if span > 0 else 1.0
        if coverage > SIDEBAND_MAX_COVERAGE:
            if warn:
                print(f"  [WARNING] the window covers {100 * coverage:.0f} % of "
                      f"the detector, so the sidebands contain signal; the "
                      f"sideband fit is SKIPPED.")
            info["sideband_background"] = "skipped (window covers detector)"
        else:
            left = (wavelength_nm >= wl_min - sideband_nm) & (wavelength_nm < wl_min)
            right = (wavelength_nm > wl_max) & (wavelength_nm <= wl_max + sideband_nm)
            if left.sum() >= 3 and right.sum() >= 3:
                xl, xr = wavelength_nm[left].mean(), wavelength_nm[right].mean()
                yl = np.median(work[:, :, left], axis=2)
                yr = np.median(work[:, :, right], axis=2)
                slope = (yr - yl) / (xr - xl)
                work = work - (yl[:, :, None] + slope[:, :, None]
                               * (wavelength_nm[None, None, :] - xl))
                info["sideband_background"] = "linear"
            else:
                work = work - np.median(work[:, :, w == 0], axis=2, keepdims=True)
                info["sideband_background"] = "flat median (sidebands too narrow)"

    # 5. system response
    if response is not None:
        good = np.isfinite(response) & (response > 0)
        work = np.where(good, work / np.where(good, response, 1.0), 0.0)
        w = w * good
        info["response_corrected"] = True

    # 6. weighted sum
    integrated = np.tensordot(work, w, axes=([2], [0]))

    # A PL map should be non-negative. Mostly negative = over-subtraction.
    vals = integrated[np.isfinite(integrated)]
    frac_neg = float(np.mean(vals < 0)) if vals.size else 0.0
    info["fraction_negative"] = round(frac_neg, 3)
    if warn and frac_neg > 0.5:
        print(f"  [WARNING] {100 * frac_neg:.0f} % of map points are NEGATIVE: "
              f"something was over-subtracted (a dark frame containing light, "
              f"or a sideband fit that ate the signal).")
    return integrated, info, background


def reduce_map(cube, wavelength_nm, window, dark=None, response=None,
               despike=SOFTWARE_DESPIKE, sidebands=SUBTRACT_SIDEBAND_BACKGROUND,
               auto_background=None, fallback=True):
    """The one reduction path used by the scan, re-integration and --replot.

    Background strategy:
      * the dark frame, if given;
      * a background estimated from the map itself if not
        (auto_background=None means "only when there is no dark");
      * if `fallback` and the dark-corrected map is mostly negative, the dark
        must contain light, so the map is redone without it.
    Returns (integrated_map, info, background).
    """
    if auto_background is None:
        auto_background = dark is None
    options = dict(despike=despike, response=response)
    integrated, info, background = integrate_window(
        cube, wavelength_nm, *window, dark=dark,
        auto_background=auto_background, sidebands=sidebands, **options)

    if fallback and dark is not None and info["fraction_negative"] > 0.5:
        print("  -> re-integrating WITHOUT the dark, using the map's own background.")
        integrated, info, background = integrate_window(
            cube, wavelength_nm, *window, dark=None,
            auto_background=True, sidebands=False, **options)
        info["note"] = "dark rejected (map went negative); auto background used"

    print(f"  corrections: {format_info(info)}")
    return integrated, info, background


# =============================================================================
#  8. PLOTTING
# =============================================================================

def map_extent(xlist, ylist):
    """imshow extent with each pixel centred on its scan coordinate."""
    dx = (xlist[1] - xlist[0]) / 2 if len(xlist) > 1 else 0.5
    dy = (ylist[1] - ylist[0]) / 2 if len(ylist) > 1 else 0.5
    return [xlist[0] - dx, xlist[-1] + dx, ylist[0] - dy, ylist[-1] + dy]


def plot_map(integrated, xlist, ylist, window, title_extra="",
             save_path=None, show=True, saturated=None):
    """The mu-PL map: x vs y, colour = integrated counts."""
    wl_min, wl_max = window
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(integrated, extent=map_extent(xlist, ylist), origin="lower",
                   aspect="equal", cmap="viridis", interpolation="nearest")
    fig.colorbar(im, ax=ax).set_label(
        f"Integrated counts ({wl_min:.1f}-{wl_max:.1f} nm)")

    if saturated is not None and np.any(saturated):   # values are lower bounds
        ys, xs = np.nonzero(saturated)
        ax.plot(np.asarray(xlist)[xs], np.asarray(ylist)[ys], "rx", ms=6, mew=1.5,
                label="saturated (lower bound)")
        ax.legend(loc="upper right", fontsize=8)

    ax.set_xlabel("X (\u00b5m)")
    ax.set_ylabel("Y (\u00b5m)")
    ax.set_title(f"\u00b5-PL map  {wl_min:.1f}-{wl_max:.1f} nm {title_extra}")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=FIGURE_DPI)
        print(f"Map image saved to {save_path}")
    if show:
        plt.show()
    return fig, ax


def plot_mean_spectrum(cube, wavelength_nm, background, window, dark_std=None,
                       save_path=None, show=True):
    """Map-averaged corrected spectrum, to check the window against the emission."""
    wl_min, wl_max = window
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(wavelength_nm, np.nanmean(cube, axis=(0, 1)) - background, lw=0.9,
            label="map mean (background corrected)")
    ax.axhline(0, color="k", lw=0.5)
    if dark_std is not None:
        ax.fill_between(wavelength_nm, -dark_std, dark_std, color="grey",
                        alpha=0.4, label="single-frame dark noise")
    ax.axvspan(wl_min, wl_max, color="orange", alpha=0.2,
               label=f"{wl_min:.0f}-{wl_max:.0f} nm")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Counts")
    ax.set_title("Map-averaged spectrum")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=FIGURE_DPI)
    if show:
        plt.show()
    return fig, ax


class LivePlot:
    """Live map + current spectrum, refreshed after every scan point."""

    def __init__(self, xlist, ylist, wavelength_nm, window):
        wl_min, wl_max = window
        plt.ion()
        self.fig, (ax_map, self.ax_spec) = plt.subplots(1, 2, figsize=(13, 5.5))
        blank = np.full((len(ylist), len(xlist)), np.nan)
        self.im = ax_map.imshow(blank, extent=map_extent(xlist, ylist),
                                origin="lower", aspect="equal", cmap="viridis",
                                interpolation="nearest")
        self.fig.colorbar(self.im, ax=ax_map).set_label("Integrated counts (dark corrected)")
        ax_map.set_xlabel("X (\u00b5m)")
        ax_map.set_ylabel("Y (\u00b5m)")
        ax_map.set_title(f"Live \u00b5-PL map  {wl_min:.0f}-{wl_max:.0f} nm  (Ctrl+C to stop)")
        self.line, = self.ax_spec.plot(wavelength_nm, np.zeros(len(wavelength_nm)), lw=0.8)
        self.ax_spec.axvspan(wl_min, wl_max, color="orange", alpha=0.2)
        self.ax_spec.set_xlabel("Wavelength (nm)")
        self.ax_spec.set_ylabel("Counts (dark corrected)")
        self.ax_spec.set_title("Current spectrum")
        self.ax_spec.grid(True, alpha=0.3)
        self.fig.tight_layout()
        plt.show(block=False)

    def update(self, integrated, spectrum):
        self.im.set_data(integrated)
        vals = integrated[np.isfinite(integrated)]
        if vals.size:
            lo, hi = float(vals.min()), float(vals.max())
            self.im.set_clim(lo, hi if hi > lo else lo + 1.0)
        self.line.set_ydata(spectrum)
        self.ax_spec.relim()
        self.ax_spec.autoscale_view()
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def close(self):
        plt.ioff()


# =============================================================================
#  9. SCAN ENGINE
# =============================================================================

def scan_order(nx, ny, serpentine=True):
    """(ix, iy) in acquisition order. Serpentine halves travel and backlash."""
    order = []
    for iy in range(ny):
        cols = range(nx - 1, -1, -1) if (serpentine and iy % 2) else range(nx)
        order.extend((ix, iy) for ix in cols)
    return order


def sweep_spectra(stage, cam, xlist, ylist, wavelength_nm, window, dark=None,
                  settle_time=SETTLE_TIME_S, serpentine=True, live_plot=True,
                  verbose=True):
    """Raster the stage and record one full spectrum per point.

    Ctrl+C stops the scan cleanly; unmeasured points stay NaN.
    Returns a dict: cube, pos_actual, saturated, diagnostics, completed.
    """
    nx, ny, npix = len(xlist), len(ylist), len(wavelength_nm)
    cube = np.full((ny, nx, npix), np.nan)
    pos_actual = np.full((ny, nx, 2), np.nan)
    preview = np.full((ny, nx), np.nan)          # quick dark-corrected map
    saturated = np.zeros((ny, nx), dtype=bool)

    w = pixel_weights(wavelength_nm, *window)
    if not (w > 0).any():
        raise ValueError(f"Window {window} nm lies outside the detector range.")
    print(f"Integration window spans {w.sum():.1f} effective CCD pixels.\n")
    dark_vec = dark if dark is not None else np.zeros(npix)

    order = scan_order(nx, ny, serpentine)
    total = len(order)
    live = LivePlot(xlist, ylist, wavelength_nm, window) if live_plot else None
    temp_start = cam.temperature()
    n_position_fails, n_done, completed = 0, 0, True
    t0 = time.perf_counter()

    try:
        for n, (ix, iy) in enumerate(order):
            t_pt = time.perf_counter()
            x, y = xlist[ix], ylist[iy]

            # Trust the encoder, not the setpoint.
            enc = move_stage(stage, x, y, settle_time)
            pos_actual[iy, ix] = enc if enc is not None else (x, y)
            if enc is not None and max(abs(enc[0] - x), abs(enc[1] - y)) > POSITION_TOL_UM:
                n_position_fails += 1
                if verbose:
                    print(f"  [warn] position error ({enc[0] - x:+.3f}, "
                          f"{enc[1] - y:+.3f}) um at point {n + 1}")

            raw = cam.acquire()
            cube[iy, ix] = raw
            n_done += 1

            # Saturation makes the integral a lower bound: flag it.
            if raw.max() >= cam.saturation_level:
                saturated[iy, ix] = True
                if verbose:
                    print(f"  [SATURATED] point {n + 1} reached {raw.max():.0f} counts")

            corrected = raw - dark_vec
            preview[iy, ix] = float(np.dot(corrected, w))
            if live:
                live.update(preview, corrected)
            if verbose:
                eta = (total - n - 1) * (time.perf_counter() - t0) / (n + 1)
                print(f"[{n + 1}/{total}] x={x:+.3f} y={y:+.3f} \u00b5m | "
                      f"{time.perf_counter() - t_pt:.2f} s | sum={preview[iy, ix]:.0f} "
                      f"| ETA {eta / 60:.1f} min")
    except KeyboardInterrupt:
        cam.abort()
        completed = False
        print(f"\n[stopped] scan interrupted after {n_done} of {total} points; "
              f"keeping what was measured.")

    elapsed = time.perf_counter() - t0
    print(f"\nScan finished: {n_done} points in {elapsed / 60:.1f} min")
    diagnostics = {"scan_duration_s": round(elapsed, 1),
                   "points_measured": n_done,
                   "scan_completed": completed,
                   "position_failures": n_position_fails,
                   "n_saturated": int(saturated.sum())}

    # CCD temperature stability
    temp_end = cam.temperature()
    if temp_start is not None and temp_end is not None:
        diagnostics.update(temp_start_C=temp_start, temp_end_C=temp_end)
        if abs(temp_end - temp_start) > TEMP_DRIFT_TOL_C:
            print(f"[WARNING] CCD temperature drifted {temp_start} -> {temp_end} C; "
                  f"the dark frame no longer describes the later points.")

    # Re-measure the first point: drift, photobleaching or laser power changes
    # are invisible in the map itself.
    if completed and n_done:
        ix0, iy0 = order[0]
        print("Re-measuring the first point to quantify drift ...")
        move_stage(stage, xlist[ix0], ylist[iy0], max(settle_time, 0.3))
        before = preview[iy0, ix0]
        after = float(np.dot(cam.acquire() - dark_vec, w))
        change = 100.0 * (after - before) / abs(before) if before else float("nan")
        diagnostics.update(drift_first_point_start=round(float(before), 1),
                           drift_first_point_end=round(after, 1),
                           drift_percent=round(change, 2))
        print(f"  First point: {before:.0f} -> {after:.0f} counts ({change:+.1f} %)")
        if abs(change) > DRIFT_WARN_PERCENT:
            print(f"  [WARNING] >{DRIFT_WARN_PERCENT:.0f} % change: suspect sample "
                  f"drift, photobleaching or laser instability.")

    move_stage(stage, xlist[0], ylist[0], 0.0)      # park at the start
    if live:
        live.close()
    return {"cube": cube, "pos_actual": pos_actual, "saturated": saturated,
            "diagnostics": diagnostics, "completed": completed}


# =============================================================================
#  10. SAVING AND LOADING
# =============================================================================

def _json_default(obj):
    """Let json.dumps handle numpy scalars and anything else as text."""
    return obj.item() if hasattr(obj, "item") else str(obj)


def save_results(folder, base_name, result, wavelength_nm, xlist, ylist,
                 integrated, window, meta, dark=None, dark_std=None):
    """Save the RAW cube (+ dark) as .npz and a tab-separated map as .txt.

    Storing the raw cube with the dark alongside keeps every correction
    reversible: the archive is the measurement, not one reduction of it.
    """
    os.makedirs(folder, exist_ok=True)
    npz_path = os.path.join(folder, base_name + ".npz")
    txt_path = os.path.join(folder, base_name + "_map.txt")
    npix = len(wavelength_nm)

    np.savez_compressed(
        npz_path,
        cube_raw=result["cube"].astype(np.float32),     # (ny, nx, npix)
        dark=np.zeros(npix) if dark is None else dark,
        dark_std=np.zeros(npix) if dark_std is None else dark_std,
        dark_available=np.array(dark is not None),
        wavelength_nm=wavelength_nm,
        xlist=xlist, ylist=ylist,
        pos_actual=result["pos_actual"],
        integrated=integrated,
        saturated=result["saturated"],
        wl_window=np.asarray(window),
        meta=np.array(json.dumps(meta, default=_json_default)),
    )
    print(f"Raw spectral cube + dark saved to {npz_path}")

    X, Y = np.meshgrid(xlist, ylist)                    # same (ny, nx) layout
    rows = np.column_stack([X.ravel(), Y.ravel(), np.arange(1, X.size + 1),
                            integrated.ravel(), result["saturated"].ravel()])
    header = [f"# {k}: {v}" for k, v in meta.items()]
    header.append(f"# integration window (nm): {window[0]} - {window[1]}")
    header.append("X(um)\tY(um)\tSerial\tIntegratedCounts\tSaturated")
    np.savetxt(txt_path, rows, fmt=["%0.3f", "%0.3f", "%d", "%.6g", "%d"],
               delimiter="\t", header="\n".join(header), comments="")
    print(f"Map summary saved to {txt_path}")
    return npz_path, txt_path


def load_results(npz_path):
    """Load a saved map; also accepts the older format with a corrected cube."""
    d = np.load(npz_path, allow_pickle=True)
    if "cube_raw" in d:
        cube = d["cube_raw"].astype(np.float64)
        dark = d["dark"] if bool(d["dark_available"]) else None
    else:
        cube, dark = d["cube"].astype(np.float64), None
    try:
        meta = json.loads(str(d["meta"]))
    except (KeyError, ValueError):
        meta = {}
    return {
        "cube": cube,
        "dark": dark,
        "dark_std": d["dark_std"] if (dark is not None and "dark_std" in d) else None,
        "wavelength_nm": d["wavelength_nm"],
        "xlist": d["xlist"],
        "ylist": d["ylist"],
        "saturated": d["saturated"] if "saturated" in d else None,
        "window": tuple(float(v) for v in d["wl_window"]),
        "meta": meta,
    }


# =============================================================================
#  11. WORKFLOW: FULL SCAN
# =============================================================================

def ask_scan_settings():
    """Collect every scan parameter up front, before touching the hardware."""
    banner("Hyperspectral \u00b5-PL map -- scan parameters", "=")
    s = {}
    s["x_range"] = (ask_float("X start (um)", DEFAULT_X_RANGE[0]),
                    ask_float("X stop  (um)", DEFAULT_X_RANGE[1]))
    s["nx"] = ask_int("Number of X points", DEFAULT_NPTS[0], minimum=1)
    s["y_range"] = (ask_float("Y start (um)", DEFAULT_Y_RANGE[0]),
                    ask_float("Y stop  (um)", DEFAULT_Y_RANGE[1]))
    s["ny"] = ask_int("Number of Y points", DEFAULT_NPTS[1], minimum=1)
    s["exposure_s"] = ask_float("Exposure time per spectrum (s)",
                                DEFAULT_EXPOSURE_S, minimum=1e-3)
    s["n_accum"] = ask_int("Accumulations per point (>1 enables cosmic-ray filter)",
                           N_ACCUMULATIONS, minimum=1)

    print("\n-- Integration window (can be changed later with --replot) --")
    s["window"] = ask_window(DEFAULT_WL_WINDOW)
    s["center_nm"] = None
    if ask_yes("Move the grating to a new centre wavelength?", default=False):
        s["center_nm"] = ask_float("Centre wavelength (nm)", 0.5 * sum(s["window"]))
    s["take_dark"] = ask_yes("Measure a dark frame? (strongly recommended)", True)

    print("\n-- Sample / measurement metadata (Enter to leave blank) --")
    s["sample"] = {key: ask_str(prompt) for key, prompt in SAMPLE_FIELDS}

    s["xlist"] = np.linspace(*s["x_range"], s["nx"])
    s["ylist"] = np.linspace(*s["y_range"], s["ny"])
    return s


def confirm_plan(s):
    """Show the scan plan and ask before starting the hardware."""
    step = lambda arr: abs(arr[1] - arr[0]) if len(arr) > 1 else 0.0
    n_points = s["nx"] * s["ny"]
    minutes = n_points * (s["exposure_s"] * s["n_accum"] + SETTLE_TIME_S + 0.35) / 60
    banner("Scan plan")
    print(f"  grid      : {s['nx']} x {s['ny']} = {n_points} points, "
          f"step {step(s['xlist']):.3f} x {step(s['ylist']):.3f} um")
    print(f"  exposure  : {s['exposure_s']} s x {s['n_accum']} accumulation(s)")
    print(f"  window    : {s['window'][0]}-{s['window'][1]} nm")
    print(f"  dark frame: {'yes' if s['take_dark'] else 'no (map-derived background)'}")
    print(f"  duration  : ~{minutes:.1f} min")
    print(f"  save to   : {SAVE_FOLDER}")
    return ask_yes("Start?", default=True)


def print_summary(dark_method, diagnostics, n_points, integrated, window,
                  wavelength_nm, dark_std=None):
    banner("Summary", "=")
    print(f"  dark frame        : {dark_method}")
    print(f"  points measured   : {diagnostics['points_measured']} / {n_points}")
    print(f"  saturated points  : {diagnostics['n_saturated']}")
    print(f"  position failures : {diagnostics['position_failures']}")
    if "drift_percent" in diagnostics:
        print(f"  drift (first pt)  : {diagnostics['drift_percent']:+.1f} %")
    vals = integrated[np.isfinite(integrated)]
    if dark_std is not None and vals.size:
        w = pixel_weights(wavelength_nm, *window)
        noise_floor = float(np.sqrt(np.sum((dark_std * w) ** 2)))
        contrast = float(vals.max() - vals.min())
        print(f"  noise floor       : ~{noise_floor:.0f} counts (integrated read+dark)")
        print(f"  map contrast      : {contrast:.0f} counts "
              f"({contrast / max(noise_floor, 1e-9):.0f}x noise floor)")


def reintegrate_loop(cube, wavelength_nm, window, dark, response, xlist, ylist,
                     saturated, path_stem):
    """Offer extra maps over other windows, with the SAME background choice."""
    while ask_yes("\nRe-integrate this cube over another window?", default=False):
        new_window = ask_window(window)
        sidebands = ask_yes("Fit a residual background from the sidebands?", False)
        integrated, _, _ = reduce_map(cube, wavelength_nm, new_window, dark=dark,
                                      response=response, sidebands=sidebands,
                                      fallback=False)
        plot_map(integrated, xlist, ylist, new_window, saturated=saturated,
                 save_path=f"{path_stem}_{new_window[0]:.0f}_{new_window[1]:.0f}nm.png")


def run_full_scan():
    s = ask_scan_settings()
    if not confirm_plan(s):
        print("Cancelled; nothing was touched.")
        return None
    xlist, ylist, window = s["xlist"], s["ylist"], s["window"]

    # ---- instruments --------------------------------------------------------
    banner("Initialising camera")
    cam = Camera()
    cam.initialise()
    print("\nConfiguring readout for lowest noise ...")
    readout_info = cam.configure_readout()

    banner("Initialising spectrograph")
    wavelength_nm, spec_meta = read_wavelength_axis(cam, s["center_nm"])
    if not window_on_detector(window, wavelength_nm):
        return None

    actual_exposure = cam.configure_acquisition(s["exposure_s"], s["n_accum"])
    print("\nTaking a throw-away frame to clear charge accumulated while idle ...")
    cam.acquire()

    banner("Initialising stage")        # before the dark: see dark_at_first_point
    amc, stage = connect_stage()

    try:
        # ---- dark frame -----------------------------------------------------
        dark, dark_std, dark_method = None, None, "skipped"
        if s["take_dark"]:
            dark, dark_std, dark_method = dark_at_first_point(
                cam, stage, (xlist[0], ylist[0]))
        response = load_system_response(SYSTEM_RESPONSE_FILE, wavelength_nm)

        # ---- scan -----------------------------------------------------------
        banner("Scanning")
        result = sweep_spectra(stage, cam, xlist, ylist, wavelength_nm, window, dark)
        if result["diagnostics"]["points_measured"] == 0:
            print("No points were measured; nothing to save.")
            return None

        # ---- final corrected map ---------------------------------------------
        banner("Applying corrections")
        cube = result["cube"]
        integrated, corr_info, background = reduce_map(
            cube, wavelength_nm, window, dark=dark, response=response)
        dark_used = dark if corr_info.get("dark_subtracted") else None
        if dark is not None and dark_used is None:
            dark_method += " (rejected after scan)"

        # ---- save -------------------------------------------------------------
        timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        sample = s["sample"]
        power = f"{sample['laser_power_uW']}uW" if sample["laser_power_uW"] else ""
        base_name = safe_filename(timestamp, "uPLmap", sample["nw_diameter"],
                                  power, sample["focus"], sample["filter"])
        meta = {"timestamp": timestamp, **sample,
                "exposure_s": actual_exposure, "accumulations": s["n_accum"],
                "ccd_temperature_C": cam.start_temperature,
                "dark_method": dark_method,
                "n_dark_frames": N_DARK_FRAMES if dark is not None else 0,
                "grid": f"{s['nx']}x{s['ny']}",
                "x_range_um": f"{s['x_range'][0]},{s['x_range'][1]}",
                "y_range_um": f"{s['y_range'][0]},{s['y_range'][1]}",
                "settle_time_s": SETTLE_TIME_S,
                "software_despike": SOFTWARE_DESPIKE,
                "system_response_file": SYSTEM_RESPONSE_FILE,
                **spec_meta, **readout_info, **result["diagnostics"], **corr_info}
        npz_path, _ = save_results(SAVE_FOLDER, base_name, result, wavelength_nm,
                                   xlist, ylist, integrated, window, meta,
                                   dark=dark, dark_std=dark_std)

        # ---- figures + summary -----------------------------------------------
        stem = os.path.join(SAVE_FOLDER, base_name)
        label = " | ".join(p for p in (sample["nw_diameter"], power) if p)
        plot_map(integrated, xlist, ylist, window,
                 title_extra=f"| {label}" if label else "",
                 save_path=f"{stem}_{window[0]:.0f}_{window[1]:.0f}nm.png",
                 show=False, saturated=result["saturated"])
        plot_mean_spectrum(cube, wavelength_nm, background, window,
                           dark_std=dark_std if dark_used is not None else None,
                           save_path=f"{stem}_mean_spectrum.png")
        print_summary(dark_method, result["diagnostics"], s["nx"] * s["ny"],
                      integrated, window, wavelength_nm,
                      dark_std if dark_used is not None else None)

        reintegrate_loop(cube, wavelength_nm, window, dark_used, response,
                         xlist, ylist, result["saturated"], stem)
    finally:
        # Stage outputs stay enabled; uncomment to switch them off:
        # for axis in stage: axis.disable()
        try:
            amc.close()
        except Exception:
            pass
        if SHUTDOWN_CAMERA_AT_END:
            cam.shutdown()

    print("\nDone.")
    return npz_path


# =============================================================================
#  12. WORKFLOW: RE-PLOT A SAVED CUBE  (no hardware needed)
# =============================================================================

def replot(npz_path, window=None, interactive=True):
    """Re-integrate a saved raw cube over any window, with chosen corrections."""
    data = load_results(npz_path)
    cube, wavelength_nm = data["cube"], data["wavelength_nm"]
    dark, saturated = data["dark"], data["saturated"]

    print(f"Loaded {npz_path}")
    print(f"  grid: {len(data['xlist'])} x {len(data['ylist'])}   "
          f"spectra: {cube.shape[2]} pixels, "
          f"{wavelength_nm.min():.2f}-{wavelength_nm.max():.2f} nm")
    print(f"  dark frame: {'present' if dark is not None else 'NOT AVAILABLE'}")
    if saturated is not None and saturated.any():
        print(f"  [warn] {int(saturated.sum())} saturated points in this map")

    if window is None:
        window = ask_window(data["window"]) if interactive else data["window"]

    if interactive:
        use_dark = dark is not None and ask_yes("Subtract the saved dark frame?", True)
        auto_bg = ask_yes("Estimate the background from the map itself "
                          "(recommended if the dark is suspect)?", not use_dark)
        sidebands = ask_yes("Also fit a residual background from the sidebands? "
                            "(only valid if the window leaves real baseline)", False)
        despike = ask_yes("Remove cosmic-ray spikes?", True)
    else:
        use_dark, auto_bg, sidebands, despike = dark is not None, None, False, True

    response = load_system_response(SYSTEM_RESPONSE_FILE, wavelength_nm)
    integrated, _, background = reduce_map(
        cube, wavelength_nm, window, dark=dark if use_dark else None,
        response=response, despike=despike, sidebands=sidebands,
        auto_background=auto_bg, fallback=not interactive)

    png = npz_path.replace(".npz", f"_{window[0]:.0f}_{window[1]:.0f}nm.png")
    plot_map(integrated, data["xlist"], data["ylist"], window, save_path=png,
             saturated=saturated, show=False)
    plot_mean_spectrum(cube, wavelength_nm, background, window)
    return integrated


# =============================================================================
#  13. ENTRY POINT
# =============================================================================

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Hyperspectral micro-PL mapping (AMC stage + SR500i + iDus 420).")
    parser.add_argument("--replot", metavar="NPZ",
                        help="re-analyse a saved .npz cube (no hardware needed)")
    parser.add_argument("window", nargs="*", type=float, metavar="NM",
                        help="with --replot: integration window start and end, nm")
    args = parser.parse_args(argv)

    if args.replot:
        if len(args.window) not in (0, 2):
            parser.error("give both window limits, e.g.  --replot file.npz 730 770")
        replot(args.replot, tuple(sorted(args.window)) if args.window else None)
    else:
        if args.window:
            parser.error("a window on the command line only applies to --replot")
        run_full_scan()


if __name__ == "__main__":
    main()
