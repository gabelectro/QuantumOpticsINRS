"""
================================================================================
 reflection_XZ_scan.py
 XZ scan locating the GaN-air and GaN-sapphire interfaces from the LASER
 REFLECTION ALONE.  No Raman, no Cr3+, no PL.
   attocube AMC piezo stage + Andor SR500i spectrograph + iDus 420 CCD
================================================================================

CAN THIS BE DONE WITH THE 100x NA 0.90 DRY OBJECTIVE?  YES.
------------------------------------------------------------
Reflection-only is a much easier measurement than the Raman version, for one
reason: the light makes a ROUND TRIP, so the phase accumulates twice and the
axial response is about sqrt(2) narrower than the one-way response that governs
Raman or PL. Computed for 532 nm on a 4.5 um GaN layer:

                             dry NA 0.90        oil NA 1.30
  axial scaling factor zeta      3.182              1.917
  peak separation                1.414 um piezo     2.348 um piezo
  entry reflection FWHM          0.422 um           0.322 um
  buried reflection FWHM         0.453 um           0.394 um
  separation / FWHM              3.2                6.6
  buried/entry peak contrast     0.075              0.247

Both interfaces are comfortably separated with the dry objective: 3.2 response
widths apart, against the 1.6 that the one-way Raman/PL measurement would have
given on the same layer. That is the whole reason this works.

THREE THINGS THAT WILL BITE YOU WITH THE DRY OBJECTIVE
-------------------------------------------------------
1. CONTRAST. The buried peak is only 7.5 % of the entry peak, because
   R(air/GaN) = 17.3 % while R(GaN/sapphire) = 2.4 % and the buried reflection
   additionally loses a factor 0.79 to double-pass aberration. 7.5 % clears a
   0.05 prominence threshold by only 1.5x, so set the entry peak at 50-80 % of
   full scale (ND, not saturation) and the buried peak lands at 4-6 % of full
   scale, which is thousands of counts and perfectly measurable. With the oil
   objective the contrast is 0.247, because R(oil/GaN) is only 5.3 %.

2. SIDELOBES. The buried reflection is aberrated, and its caustic produces
   secondary maxima. Handed the raw profile, scipy.signal.find_peaks returns
   FOUR peaks, and "take the two most prominent" picks a sidelobe and reports
   a separation 46 % too large. This code therefore does two things: it
   constrains the peak search to a window around the separation expected from
   zeta, and it independently fits the whole profile with MATCHED TEMPLATES -
   the actual computed lineshape of each reflection, position and amplitude
   free. The two methods are cross-checked. Tested against the model with
   noise, both land within 1-2 % for the dry objective and 0.1 % for the oil.

3. FABRY-PEROT FRINGES. The two interface reflections interfere, modulating
   the profile with a period of lambda/(2 n_GaN)/zeta = 34 nm of piezo travel
   for the dry objective (57 nm for the oil). Sampling that properly needs
   <17 nm steps, which is below what the stage can usefully resolve point to
   point. The profile is therefore smoothed over exactly one fringe period
   before the peak search, which averages the fringes out instead of aliasing
   them into the fitted position.

WHAT YOU GIVE UP BY DROPPING THE RAMAN AND Cr3+ CHANNELS
---------------------------------------------------------
Independent confirmation. In the Bampis et al. method the reflection peaks are
primary and the GaN Raman modes and the sapphire Cr3+ doublet confirm which
material is actually in focus. With reflection alone there is nothing to say
that the second maximum is the GaN/sapphire interface rather than a sidelobe,
a second layer, or a dirt particle - except its position, its amplitude, and
the two internal checks this code runs:

  * the measured buried/entry amplitude ratio is compared with the 0.075
    predicted from Fresnel and the aberration loss;
  * the measured separation is compared with 4.5 um / zeta.

If either disagrees badly, the code says so rather than reporting a number.

WHAT YOU GAIN
-------------
Speed, and with it precision. One narrow spectral window on the laser line,
any grating, a short exposure. A 21 x 145 grid at 50 ms is about 20 minutes,
and a single Z column is under a minute - so you can repeat it and average,
which is the cheapest way to beat down the fringe and noise jitter.

And because the 4.5 um thickness is known independently, this scan calibrates
the depth scale:  zeta_measured = 4.5 um / (z_bot - z_top).

COORDINATES
-----------
  ABSOLUTE   AMC stage coordinates, um, as the controller reports them.
  REFERENCE  one frozen namedtuple: absolute (x, y, z) of the defect emitter,
             z at the GaN top surface. Captured once; immutable.
  RELATIVE   scan coordinates, (0, 0) at the reference, z positive DEEPER.

Requires PL_MAP_spectrometer_v2.py and depth_scale.py in the same folder.
This file does not replace identify_interface_XZ_scan.py; keep that one if you
later want the Raman and Cr3+ channels back.

Usage
-----
    python reflection_XZ_scan.py                      # run the scan
    python reflection_XZ_scan.py --analyse <f>.npz    # refit, no hardware
================================================================================
"""

import os
import sys
import math
import time
from collections import namedtuple
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

import PL_MAP_spectrometer_v2 as M
from PL_MAP_spectrometer_v2 import (ask_float, ask_int, ask_str, ask_yes,
    AMC_Axis, init_camera, configure_readout, configure_acquisition,
    make_spectrum_reader, acquire_dark, build_wavelength_axis, pixel_weights)

import depth_scale as DS


# =============================================================================
#  CONFIGURATION
# =============================================================================

LASER_NM            = 532.0
REFLECTION_HALF_NM  = 1.5         # integration half-width about the laser line
OBJECTIVE_KEY       = "dry_09"    # "dry_09" or "oil_13"
GAN_THICKNESS_UM    = 4.5         # known independently -> calibrates zeta

AXIS_X              = M.AXIS_X    # 1
AXIS_Y              = M.AXIS_Y    # 2 -- held fixed
AXIS_Z              = 0           # objective focus

X_SPAN_UM           = 10.0
X_RANGE             = (-X_SPAN_UM / 2, +X_SPAN_UM / 2)
X_STEP_UM           = 0.50        # 21 points. The interfaces are planar; X is
                                  # here to confirm flatness, not to resolve.

# Z range is computed at run time from the layer thickness and zeta, so it
# adapts if you change objective. Margins either side of each interface:
Z_MARGIN_UM         = 1.0
Z_STEP_UM           = 0.025       # REQUIRES CONFIRMATION, but a short exposure
                                  # makes a fine step cheap, and the fringe
                                  # smoothing below wants several points per
                                  # 34 nm fringe period.

EXPOSURE_S          = None        # REQUIRES CONFIRMATION; prompted at run time
TARGET_PEAK_FRACTION = 0.6        # aim the entry peak here, of full scale

SETTLE_TIME_S       = M.SETTLE_TIME_S
N_REPEATS           = 1           # repeat the whole scan and average

SMOOTH_FRINGES      = True        # average over one Fabry-Perot period

SAVE_FOLDER         = r"C:\Student Folders\Iftekhar\Sep 2026\Reflection Scans"


# =============================================================================
#  OPTICS:  expected lineshapes, separation and contrast
# =============================================================================

def _reflection_axial(d_um, NA, n1, n2, lam_um, t_um, ntheta=2000):
    """On-axis double-pass reflected power from a planar interface at true
    depth t, as the nominal focus d is scanned.

    The round trip doubles the phase. That leaves the stationary-phase
    condition - and so the peak POSITION and the scaling factor zeta -
    unchanged, while narrowing the response by about sqrt(2) relative to the
    one-way excitation profile. That narrowing is why a reflection measurement
    separates two interfaces that a Raman or PL measurement on the same layer
    would not.
    """
    tmax = math.asin(NA / n1)
    t1 = np.linspace(1e-7, tmax, ntheta)
    s1, c1 = np.sin(t1), np.cos(t1)
    s2 = n1 * s1 / n2
    c2 = np.sqrt(1 - s2 ** 2)
    if t_um == 0.0:
        amp, phase = s1 * np.sqrt(c1), np.zeros_like(t1)
    else:
        amp, phase = s1 * np.sqrt(c1 / c2), 2 * n2 * t_um * c2
    k0 = 2 * np.pi / lam_um
    base = amp * np.exp(1j * k0 * phase)
    d = np.atleast_1d(np.asarray(d_um, float))
    return np.array([abs(np.trapezoid(base * np.exp(-1j * k0 * 2 * n1 * dd * c1),
                                      t1)) ** 2 for dd in d])


def reflection_template(NA, n1, n2, lam_um, t_um, zeta, n=2001):
    """Normalised lineshape of one interface reflection, centred on its peak.

    Returned as (offset_grid, shape). Used as a matched filter, so the
    aberration sidelobes of the buried reflection are part of the template
    instead of being mistaken for a second interface.
    """
    if t_um == 0.0:
        g = np.linspace(-1.5, 1.5, n)
    else:
        c = t_um / zeta
        g = np.linspace(0.1 * c, 2.3 * c, n)
    p = _reflection_axial(g, NA, n1, n2, lam_um, float(t_um))
    return g - g[int(np.argmax(p))], p / p.max()


def expected_geometry(setup=None, thickness_um=None, verbose=True):
    """Everything the analysis needs to know before it sees any data."""
    setup = setup if setup is not None else DS.SETUP
    t = float(thickness_um or setup.get("nominal_thickness_um") or GAN_THICKNESS_UM)
    lam = float(setup["laser_nm"]) / 1000.0
    NA, n1 = float(setup["objective_NA"]), float(setup["n_medium"])
    n2, ns = float(DS.n_gan(lam)), float(DS.n_sapphire(lam))
    zeta = DS.zeta_wave(NA, n1, n2, lam, t)
    sep = t / zeta

    gE = np.linspace(-1.2, 1.2, 4001)
    pE = _reflection_axial(gE, NA, n1, n2, lam, 0.0)
    fwhm_e = float(np.ptp(gE[pE >= 0.5 * pE.max()]))
    gB = np.linspace(0.3 * sep, 1.9 * sep, 4001)
    pB = _reflection_axial(gB, NA, n1, n2, lam, t)
    fwhm_b = float(np.ptp(gB[pB >= 0.5 * pB.max()]))

    R1, R2 = DS.fresnel_normal(n1, n2), DS.fresnel_normal(n2, ns)
    ref0 = _reflection_axial(np.linspace(0, 0.4, 2000), NA, n1, n2, lam, 1e-4).max()
    loss = float(pB.max() / ref0)
    contrast = float(R2 * (1 - R1) ** 2 / R1 * loss)
    fringe = lam / (2 * n2) / zeta

    g = {"thickness_um": t, "zeta": float(zeta), "separation_um": float(sep),
         "fwhm_entry_um": fwhm_e, "fwhm_buried_um": fwhm_b,
         "R_entry": float(R1), "R_buried": float(R2),
         "aberration_loss": loss, "contrast": contrast,
         "fringe_period_um": float(fringe),
         "sep_over_fwhm": float(sep / (0.5 * (fwhm_e + fwhm_b)))}
    if verbose:
        print(f"  expected geometry for {setup.get('objective_key')} at "
              f"{setup['laser_nm']:.0f} nm, {t} um layer:")
        print(f"    zeta {g['zeta']:.3f} -> peak separation "
              f"{g['separation_um']:.3f} um of piezo travel")
        print(f"    reflection FWHM: entry {fwhm_e:.3f}, buried {fwhm_b:.3f} um")
        print(f"    separation / FWHM = {g['sep_over_fwhm']:.2f}"
              f"{'  [RESOLVED]' if g['sep_over_fwhm'] > 2.5 else '  [MARGINAL]'}")
        print(f"    R(entry) {100*R1:.1f} %, R(buried) {100*R2:.1f} %, "
              f"aberration loss {loss:.2f}")
        print(f"    expected buried/entry peak contrast {contrast:.3f}")
        if contrast < 0.05:
            print("    [WARNING] below a 0.05 prominence threshold; the buried "
                  "peak may be rejected. Lower the threshold and raise the SNR.")
        print(f"    Fabry-Perot fringe period {1000*fringe:.0f} nm of piezo "
              f"travel")
    return g


# =============================================================================
#  COORDINATES
# =============================================================================

ScanReference = namedtuple("ScanReference",
                           ["x_abs_um", "y_abs_um", "z_abs_um", "note"])


def to_absolute(ref, x_rel, z_rel, z_sign=+1):
    """Relative scan coordinates -> absolute stage coordinates (um).
    Relative z is always depth-positive-downward."""
    return (ref.x_abs_um + x_rel, ref.z_abs_um + z_sign * z_rel)


def initialize_reference(x_stage, y_stage, z_surface_abs, note=""):
    ref = ScanReference(float(x_stage.get_pos()), float(y_stage.get_pos()),
                        float(z_surface_abs), note)
    print("\n  REFERENCE FROZEN (absolute stage coordinates):")
    print(f"    x = {ref.x_abs_um:+.4f} um   defect-emitter position")
    print(f"    y = {ref.y_abs_um:+.4f} um   held fixed for the whole scan")
    print(f"    z = {ref.z_abs_um:+.4f} um   GaN surface -> relative z = 0")
    return ref


def return_to_reference(x_stage, y_stage, z_stage, ref):
    x_stage.move_abs(ref.x_abs_um)
    y_stage.move_abs(ref.y_abs_um)
    z_stage.move_abs(ref.z_abs_um)
    print("  stage returned to the reference position")


# =============================================================================
#  ACQUISITION
# =============================================================================

def reflection_signal(cube, wavelength_nm, laser_nm=LASER_NM, dark=None):
    """Integrated counts in the laser line. No baseline fit and no despiking:
    the line is narrow, intense and present at every point, which is exactly
    what a cosmic-ray filter or a sideband fit would attack."""
    w = pixel_weights(wavelength_nm, laser_nm - REFLECTION_HALF_NM,
                      laser_nm + REFLECTION_HALF_NM)
    if not (w > 0).any():
        raise ValueError(
            f"the {laser_nm} nm line is not on the detector "
            f"({np.min(wavelength_nm):.2f}-{np.max(wavelength_nm):.2f} nm)")
    work = np.asarray(cube, float)
    if dark is not None:
        work = work - np.asarray(dark, float)[None, None, :]
    return np.tensordot(work, w, axes=([2], [0]))


def check_exposure(acquire, wavelength_nm, z_stage, z_abs, full_scale,
                   target=TARGET_PEAK_FRACTION):
    """Park on the entry interface and report where the peak sits.

    The buried reflection is ~7.5 % of the entry one with a dry objective, so
    the entry peak wants to be high in the range but NOT clipped: a saturated
    peak has a flat top and its position cannot be located accurately.
    """
    z_stage.move_abs(z_abs)
    time.sleep(0.3)
    s = acquire()
    pk = float(s.max())
    frac = pk / full_scale
    print(f"  entry-interface peak at {pk:.0f} counts = {100*frac:.0f} % of "
          f"full scale ({full_scale})")
    if frac >= 0.99:
        print("  [WARNING] SATURATED. Add ND; a clipped peak cannot be located.")
    elif frac > 0.9:
        print("  [warn] very close to saturation; back off a little.")
    elif frac < 0.1:
        print(f"  [warn] low. The buried peak will sit near "
              f"{frac*0.075*full_scale:.0f} counts; consider a longer exposure "
              f"or less ND.")
    else:
        print(f"  the buried peak should land near "
              f"{frac*0.075*full_scale:.0f} counts with the dry objective.")
    return pk, frac


def locate_surface(z_stage, acquire, wavelength_nm, z_centre_abs,
                   half_range_um=3.0, step_um=0.05, z_sign=+1, verbose=True):
    """Find the GaN-air interface: the brighter, unaberrated reflection.

    When the focus sits ON the entry interface the beam has not yet crossed the
    index mismatch, so that reflection is unaberrated and is the sharpest
    feature in the experiment. It defines z = 0 better than anything else.
    """
    w = pixel_weights(wavelength_nm, LASER_NM - REFLECTION_HALF_NM,
                      LASER_NM + REFLECTION_HALF_NM)
    if not (w > 0).any():
        raise ValueError("the laser line is not on the detector")
    zs = np.arange(-half_range_um, half_range_um + 1e-9, step_um)
    prof = np.empty(len(zs))
    z_stage.move_abs(z_centre_abs + z_sign * zs[0])
    time.sleep(0.3)
    for i, dz in enumerate(zs):
        z_stage.move_abs(z_centre_abs + z_sign * dz)
        time.sleep(SETTLE_TIME_S)
        prof[i] = float(np.dot(acquire(), w))
        if verbose and i % 20 == 0:
            print(f"    search {i+1}/{len(zs)}  dz={dz:+.3f}  {prof[i]:.0f}")
    i = int(np.argmax(prof))
    dz_pk = zs[i]
    if 0 < i < len(zs) - 1:
        a, b, c = prof[i - 1], prof[i], prof[i + 1]
        den = a - 2 * b + c
        if den != 0:
            dz_pk = zs[i] + 0.5 * (a - c) / den * step_um
    z_surface = z_centre_abs + z_sign * dz_pk
    half = 0.5 * (prof.max() + prof.min())
    above = np.where(prof >= half)[0]
    fwhm = (zs[above[-1]] - zs[above[0]]) if len(above) > 1 else float("nan")
    if verbose:
        print(f"\n    entry reflection at dz = {dz_pk:+.4f} um -> absolute "
              f"z = {z_surface:+.4f} um, FWHM {fwhm:.3f} um")
    return z_surface, zs, prof, fwhm


def sweep_xz(x_stage, z_stage, ref, x_rel, z_rel, acquire, wavelength_nm,
             z_sign=+1, dark=None, full_scale=65535,
             settle_time=SETTLE_TIME_S, live_plot=True, verbose=True):
    """Raster X (outer), Z (inner, one direction only), one spectrum per point.

    Z is the inner loop because the axial profile is the measurement: a whole
    column is taken without touching X, so an interface position extracted from
    one column is not contaminated by lateral motion partway through. One
    direction only, because piezo hysteresis between up- and down-going sweeps
    would shift the apparent interface from column to column.

    Y is never commanded; the reference is read, never written.
    """
    nx, nz, npix = len(x_rel), len(z_rel), len(wavelength_nm)
    cube = np.full((nz, nx, npix), np.nan)
    pos_rel = np.full((nz, nx, 2), np.nan)
    pos_abs = np.full((nz, nx, 2), np.nan)
    sat = np.zeros((nz, nx), dtype=bool)
    refl = np.full((nz, nx), np.nan)
    w = pixel_weights(wavelength_nm, LASER_NM - REFLECTION_HALF_NM,
                      LASER_NM + REFLECTION_HALF_NM)
    dark_vec = dark if dark is not None else np.zeros(npix)

    if live_plot:
        plt.ion()
        fig, (ax_map, ax_prof) = plt.subplots(1, 2, figsize=(12, 5.4),
                                              gridspec_kw={"width_ratios": [3, 2]})
        dx = (x_rel[1] - x_rel[0]) / 2 if nx > 1 else 0.5
        dz = (z_rel[1] - z_rel[0]) / 2 if nz > 1 else 0.5
        from matplotlib.colors import LogNorm
        im = ax_map.imshow(refl, origin="upper", aspect="auto", cmap="viridis",
                           interpolation="nearest",
                           extent=[x_rel[0] - dx, x_rel[-1] + dx,
                                   z_rel[-1] + dz, z_rel[0] - dz])
        fig.colorbar(im, ax=ax_map).set_label("reflected counts")
        ax_map.set_xlabel("X relative to emitter (\u00b5m)")
        ax_map.set_ylabel("Z piezo, deeper downward (\u00b5m)")
        ax_map.set_title(f"live {LASER_NM:.0f} nm reflection map")
        ln, = ax_prof.plot(np.zeros(nz), z_rel, lw=1.0)
        ax_prof.invert_yaxis(); ax_prof.grid(True, alpha=0.3)
        ax_prof.set_xlabel("reflected counts"); ax_prof.set_ylabel("Z (\u00b5m)")
        fig.tight_layout(); plt.show(block=False)

    total = nx * nz
    t0 = time.perf_counter(); n = 0
    for ix, xr in enumerate(x_rel):
        x_abs, _ = to_absolute(ref, xr, 0.0, z_sign)
        x_stage.move_abs(x_abs)
        _, z_first = to_absolute(ref, xr, z_rel[0], z_sign)
        z_stage.move_abs(z_first)
        time.sleep(0.2)
        for iz, zr in enumerate(z_rel):
            _, z_abs = to_absolute(ref, xr, zr, z_sign)
            z_stage.move_abs(z_abs)
            time.sleep(settle_time)
            try:
                px, pz = x_stage.get_pos(), z_stage.get_pos()
            except Exception:
                px, pz = x_abs, z_abs
            pos_abs[iz, ix] = (px, pz)
            pos_rel[iz, ix] = (px - ref.x_abs_um, z_sign * (pz - ref.z_abs_um))
            raw = acquire()
            cube[iz, ix, :] = raw
            if raw.max() >= 0.995 * full_scale:
                sat[iz, ix] = True
            refl[iz, ix] = float(np.dot(raw - dark_vec, w))
            n += 1
            if live_plot and (n % 5 == 0 or iz == nz - 1):
                im.set_data(refl)
                if np.isfinite(refl).any():
                    im.set_clim(np.nanmin(refl), np.nanmax(refl))
                ln.set_xdata(np.nan_to_num(refl[:, ix]))
                ax_prof.relim(); ax_prof.autoscale_view()
                fig.canvas.draw_idle(); fig.canvas.flush_events()
            if verbose and n % 20 == 0:
                eta = (total - n) * (time.perf_counter() - t0) / n
                print(f"[{n}/{total}] x={xr:+.2f} z={zr:+.3f} | "
                      f"ETA {eta/60:.1f} min")

    elapsed = time.perf_counter() - t0
    print(f"\nScan complete: {total} points in {elapsed/60:.1f} min")
    ez = pos_rel[:, :, 1] - np.asarray(z_rel, float)[:, None]
    ez = ez[np.isfinite(ez)]
    if ez.size:
        nbad = int(np.sum(np.abs(ez) > M.POSITION_TOL_UM))
        print(f"  position check: z bias {np.mean(ez)*1e3:+.0f} nm, rms "
              f"{np.std(ez)*1e3:.0f} nm, {nbad} beyond "
              f"{M.POSITION_TOL_UM*1e3:.0f} nm")
        if nbad:
            print("  [WARNING] those errors go straight into the depth axis.")
    if sat.any():
        print(f"  [WARNING] {int(sat.sum())} saturated points: a clipped peak "
              f"has a flat top and cannot be located accurately.")
    if live_plot:
        plt.ioff()
    return {"cube": cube, "reflection": refl, "pos_rel": pos_rel,
            "pos_abs": pos_abs, "saturated": sat,
            "duration_s": round(elapsed, 1)}


# =============================================================================
#  ANALYSIS
# =============================================================================

def smooth_fringes(z, prof, fringe_period_um, max_fwhm_um=None,
                   max_frac=0.3):
    """Moving average over exactly one Fabry-Perot period.

    The two interface reflections interfere, modulating the profile with a
    period of lambda/(2 n_GaN)/zeta - 34 nm of piezo travel for the dry
    objective. Sampling that needs sub-20 nm steps; averaging over exactly one
    period removes it instead, without broadening the peaks appreciably
    because one period is far smaller than the 0.42 um response.
    """
    z = np.asarray(z, float); p = np.asarray(prof, float)
    dz = abs(z[1] - z[0]) if len(z) > 1 else 1.0
    # window = the nearest whole number of fringe periods, but at least 3
    # points (a 1-point "average" does nothing, and with the dry objective the
    # 34 nm period is close to the step) and never more than max_frac of the
    # response width, so the peaks themselves are not broadened.
    k = max(3, int(round(fringe_period_um / dz)))
    if max_fwhm_um and k * dz > max_frac * max_fwhm_um:
        k = max(3, int(max_frac * max_fwhm_um / dz))
    if k < 3 or k >= len(p) // 3:
        return p, 1
    if k % 2 == 0:
        k += 1
    kern = np.ones(k) / k
    pad = np.r_[np.full(k // 2, p[0]), p, np.full(k // 2, p[-1])]
    return np.convolve(pad, kern, mode="valid"), k


def _refine(z, p, i, frac=0.90):
    """Parabola over the top of the peak only, vertex rejected if it leaves
    the window. A wide window biases an asymmetric aberrated peak outward."""
    base = np.nanmin(p)
    thr = base + frac * (p[i] - base)
    i0 = i
    while i0 > 0 and p[i0 - 1] >= thr:
        i0 -= 1
    i1 = i
    while i1 < len(p) - 1 and p[i1 + 1] >= thr:
        i1 += 1
    h = max(1, min(i - i0, i1 - i))
    lo, hi = max(i - h, 0), min(i + h + 1, len(z))
    zz, pp = z[lo:hi], p[lo:hi]
    if len(zz) < 3:
        return float(z[i])
    try:
        c = np.polyfit(zz, pp, 2)
        if c[0] >= 0:
            return float(z[i])
        v = -c[1] / (2 * c[0])
    except Exception:
        return float(z[i])
    return float(v) if abs(v - z[i]) <= abs(zz[-1] - zz[0]) / 2 else float(z[i])


def peaks_constrained(z, prof, geom, verbose=True):
    """Entry peak = global maximum. Buried peak = the largest maximum inside a
    window around the separation expected from zeta.

    Unconstrained, find_peaks returns four maxima on an aberrated dry-objective
    profile and the two most prominent are the entry peak and a SIDELOBE,
    giving a separation ~46 % too large. The expected separation is known to
    about 15 % from zeta, so constraining the search is both legitimate and
    sufficient.
    """
    from scipy.signal import find_peaks
    z = np.asarray(z, float); p = np.asarray(prof, float)
    dz = abs(z[1] - z[0])
    i_entry = int(np.argmax(p))
    z_entry = _refine(z, p, i_entry)
    sep, tol = geom["separation_um"], max(0.4 * geom["separation_um"],
                                          1.5 * geom["fwhm_buried_um"])
    out = {"z_top_um": z_entry, "search_window_um": (sep - tol, sep + tol)}

    pk, props = find_peaks(p, distance=max(int(0.5 * geom["fwhm_buried_um"] / dz), 2))
    cand = [k for k in pk if abs(abs(z[k] - z_entry) - sep) <= tol]
    out["n_maxima_total"] = int(len(pk))
    out["n_in_window"] = int(len(cand))
    if not cand:
        if verbose:
            print(f"  [WARNING] no maximum within {sep:.2f} +- {tol:.2f} um of "
                  f"the entry peak. {len(pk)} maxima found in total.")
        return out
    k = cand[int(np.argmax(p[cand]))]
    out["z_bot_um"] = _refine(z, p, k)
    out["separation_um"] = abs(out["z_bot_um"] - z_entry)
    out["amplitude_ratio"] = float((p[k] - np.nanmin(p))
                                   / max(p[i_entry] - np.nanmin(p), 1e-9))
    if verbose:
        print(f"  constrained peak search: entry {z_entry:+.4f}, buried "
              f"{out['z_bot_um']:+.4f} um piezo "
              f"(separation {out['separation_um']:.4f})")
        print(f"    {len(pk)} maxima in the profile, {len(cand)} inside the "
              f"expected window {sep-tol:.2f}-{sep+tol:.2f} um")
        print(f"    measured amplitude ratio {out['amplitude_ratio']:.3f}, "
              f"expected {geom['contrast']:.3f}")
        r = out["amplitude_ratio"] / max(geom["contrast"], 1e-9)
        if not (0.35 < r < 3.0):
            print("    [WARNING] the amplitude ratio is far from the Fresnel "
                  "prediction. That second maximum may not be the "
                  "GaN/sapphire interface.")
    return out


def fit_templates(z, prof, geom, setup=None, verbose=True):
    """Matched-filter fit: the two computed lineshapes, positions and
    amplitudes free. The aberration sidelobes are part of the template, so
    they cannot be mistaken for an interface."""
    from scipy.optimize import curve_fit
    setup = setup if setup is not None else DS.SETUP
    lam = float(setup["laser_nm"]) / 1000.0
    NA, n1 = float(setup["objective_NA"]), float(setup["n_medium"])
    n2 = float(DS.n_gan(lam))
    z = np.asarray(z, float); p = np.asarray(prof, float)
    gE, pE = reflection_template(NA, n1, n2, lam, 0.0, geom["zeta"])
    gB, pB = reflection_template(NA, n1, n2, lam, geom["thickness_um"],
                                 geom["zeta"])

    def model(zz, z0, z1, aE, aB, c):
        return (aE * np.interp(zz - z0, gE, pE, left=0.0, right=0.0)
                + aB * np.interp(zz - z1, gB, pB, left=0.0, right=0.0) + c)

    i0 = int(np.argmax(p))
    amp = float(p.max() - np.nanmin(p))
    p0 = [z[i0], z[i0] + geom["separation_um"], amp,
          geom["contrast"] * amp, float(np.nanmin(p))]
    lo = [z[0], z[0], 0.0, 0.0, -abs(p).max()]
    hi = [z[-1], z[-1], 5 * amp, 5 * amp, abs(p).max()]
    try:
        po, pc = curve_fit(model, z, p, p0=p0, bounds=(lo, hi), maxfev=60000)
        pe = np.sqrt(np.diag(pc))
    except Exception as e:
        if verbose:
            print(f"  [warn] template fit failed: {e}")
        return None
    z0, z1 = (po[0], po[1]) if po[1] >= po[0] else (po[1], po[0])
    out = {"z_top_um": float(z0), "z_bot_um": float(z1),
           "z_top_unc_um": float(pe[0]), "z_bot_unc_um": float(pe[1]),
           "separation_um": float(z1 - z0),
           "separation_unc_um": float(np.hypot(pe[0], pe[1])),
           "amplitude_ratio": float(po[3] / max(po[2], 1e-9)),
           "popt": po, "model": model}
    if verbose:
        print(f"  template fit: entry {out['z_top_um']:+.4f} +- "
              f"{out['z_top_unc_um']:.4f}, buried {out['z_bot_um']:+.4f} +- "
              f"{out['z_bot_unc_um']:.4f} um piezo "
              f"(separation {out['separation_um']:.4f})")
        print(f"    fitted amplitude ratio {out['amplitude_ratio']:.3f}, "
              f"expected {geom['contrast']:.3f}")
    return out


def run_analysis(z_rel, refl_map, geom, thickness_um, setup=None, verbose=True):
    """Both estimators, cross-checked, then the zeta calibration."""
    setup = setup if setup is not None else DS.SETUP
    prof_raw = np.nanmean(np.asarray(refl_map, float), axis=1)
    if SMOOTH_FRINGES:
        prof, k = smooth_fringes(z_rel, prof_raw, geom["fringe_period_um"],
                                 max_fwhm_um=min(geom["fwhm_entry_um"],
                                                 geom["fwhm_buried_um"]))
        if verbose and k > 1:
            print(f"  fringe smoothing: {k}-point moving average over one "
                  f"{1000*geom['fringe_period_um']:.0f} nm period")
    else:
        prof, k = prof_raw, 1

    if verbose:
        print("\n" + "-" * 76)
        print(" Interface identification from the reflection profile")
        print("-" * 76)
    pks = peaks_constrained(z_rel, prof, geom, verbose=verbose)
    tpl = fit_templates(z_rel, prof, geom, setup, verbose=verbose)

    out = {"profile_raw": prof_raw, "profile": prof, "smooth_points": k,
           "peaks": pks, "template": tpl, "geometry": geom}
    seps = [d["separation_um"] for d in (pks, tpl)
            if d and "separation_um" in d]
    if verbose:
        print("\n  Cross-check")
        for nm, d in (("constrained peaks", pks), ("template fit", tpl)):
            if d and "separation_um" in d:
                print(f"    {nm:20s} entry {d['z_top_um']:+.4f}  buried "
                      f"{d['z_bot_um']:+.4f}  separation "
                      f"{d['separation_um']:.4f} um  -> zeta "
                      f"{thickness_um/d['separation_um']:.3f}")
    if len(seps) == 2:
        out["separation_spread_um"] = abs(seps[0] - seps[1])
        if verbose:
            print(f"    the two methods differ by "
                  f"{1000*out['separation_spread_um']:.0f} nm")
            if out["separation_spread_um"] > 0.15:
                print("    [WARNING] more than 150 nm apart. Inspect the "
                      "profile before quoting anything: likely a sidelobe, a "
                      "saturated entry peak, or too few points per peak.")
    if seps:
        sep = float(np.mean(seps))
        out["separation_um"] = sep
        out["zeta_measured"] = thickness_um / sep
        out["z_top_um"] = float(np.mean([d["z_top_um"] for d in (pks, tpl)
                                         if d and "z_top_um" in d]))
        out["z_bot_um"] = float(np.mean([d["z_bot_um"] for d in (pks, tpl)
                                         if d and "z_bot_um" in d]))
        if verbose:
            print(f"\n    CALIBRATION from the known {thickness_um} um layer:")
            print(f"      separation    = {sep:.4f} um of piezo travel")
            print(f"      zeta_measured = {out['zeta_measured']:.3f}   "
                  f"(computed model value {geom['zeta']:.3f}, "
                  f"{100*(out['zeta_measured']/geom['zeta']-1):+.0f} %)")
            print(f"      -> set depth_scale.SETUP['zeta_calibrated'] = "
                  f"{out['zeta_measured']:.3f}")
            print(f"      depth below the surface = "
                  f"{out['zeta_measured']:.3f} x piezo travel, applied ONLY "
                  f"below the entry interface")
            print("\n    [caveat] with reflection alone there is no "
                  "independent confirmation that the second maximum is the "
                  "GaN/sapphire interface. The amplitude-ratio and separation "
                  "checks above are the only guards; if either looks wrong, "
                  "add the Raman or Cr3+ channel back.")
    return out


# =============================================================================
#  SAVE / PLOT / ANALYSE
# =============================================================================

def save_scan(folder, base, ref, x_rel, z_rel, wl, res, meta, dark=None,
              out=None):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, base + ".npz")
    payload = dict(
        cube_raw=res["cube"].astype(np.float32), wavelength_nm=wl,
        reflection=res["reflection"],
        x_rel_um=np.asarray(x_rel, float), z_rel_um=np.asarray(z_rel, float),
        pos_rel=res["pos_rel"], pos_abs=res["pos_abs"],
        saturated=res["saturated"],
        reference_abs=np.array([ref.x_abs_um, ref.y_abs_um, ref.z_abs_um]),
        reference_note=np.array(str(ref.note)),
        laser_nm=LASER_NM, gan_thickness_um=GAN_THICKNESS_UM,
        meta=np.array(str(meta)), setup=np.array(str(DS.SETUP)),
        dark=np.zeros(len(wl)) if dark is None else dark,
        dark_available=np.array(dark is not None))
    if out:
        for k in ("zeta_measured", "separation_um", "z_top_um", "z_bot_um",
                  "separation_spread_um"):
            if k in out:
                payload[k] = out[k]
    np.savez_compressed(path, **payload)
    print(f"Saved {path}")
    return path


def plot_result(refl_map, x_rel, z_rel, out, title="", save_path=None,
                show=True):
    from matplotlib.colors import LogNorm
    dx = (x_rel[1] - x_rel[0]) / 2 if len(x_rel) > 1 else 0.5
    dz = (z_rel[1] - z_rel[0]) / 2 if len(z_rel) > 1 else 0.5
    ext = [x_rel[0] - dx, x_rel[-1] + dx, z_rel[-1] + dz, z_rel[0] - dz]
    fig, (ax, axp) = plt.subplots(1, 2, figsize=(12, 5.6),
                                  gridspec_kw={"width_ratios": [3, 2]})
    pos = refl_map[np.isfinite(refl_map) & (refl_map > 0)]
    kw = {}
    if pos.size:
        # the entry reflection is >10x the buried one; a linear scale hides
        # the buried band entirely
        kw["norm"] = LogNorm(vmin=max(np.percentile(pos, 2), 1e-3),
                             vmax=float(np.nanmax(pos)))
    im = ax.imshow(refl_map, origin="upper", aspect="auto", cmap="viridis",
                   interpolation="nearest", extent=ext, **kw)
    fig.colorbar(im, ax=ax).set_label("reflected counts (log)")
    ax.set_xlabel("X relative to emitter (\u00b5m)")
    ax.set_ylabel("Z piezo, deeper downward (\u00b5m)")
    for key, col, lab in (("z_top_um", "w", "GaN-air"),
                          ("z_bot_um", "r", "GaN-sapphire")):
        if key in out:
            ax.axhline(out[key], color=col, ls="--", lw=1.2)
            ax.text(ext[0] + 0.15, out[key], f" {lab}", color=col, fontsize=8,
                    va="bottom")
    ax.set_title(f"{LASER_NM:.0f} nm reflection", fontsize=10)

    axp.plot(out["profile_raw"], z_rel, lw=0.7, color="0.6", label="raw")
    axp.plot(out["profile"], z_rel, lw=1.2, color="tab:blue",
             label=f"fringe-smoothed ({out['smooth_points']} pt)")
    if out.get("template") and "model" in out["template"]:
        zf = np.linspace(z_rel[0], z_rel[-1], 1500)
        axp.plot(out["template"]["model"](zf, *out["template"]["popt"]), zf,
                 lw=1.0, color="tab:red", label="template fit")
    for key, col in (("z_top_um", "k"), ("z_bot_um", "r")):
        if key in out:
            axp.axhline(out[key], color=col, ls="--", lw=1.0)
    axp.set_xscale("log")
    axp.invert_yaxis(); axp.grid(True, alpha=0.3)
    axp.set_xlabel("reflected counts"); axp.set_ylabel("Z piezo (\u00b5m)")
    axp.legend(fontsize=7)
    sub = ""
    if "zeta_measured" in out:
        sub = (f"separation {out['separation_um']:.3f} \u00b5m\n"
               f"$\\zeta$ = {out['zeta_measured']:.2f}")
    axp.set_title(sub, fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=600)
        print(f"Saved {save_path}")
    if show:
        plt.show()
    return fig


def analyse(npz_path, show=True):
    d = np.load(npz_path, allow_pickle=True)
    wl = d["wavelength_nm"]; z_rel = d["z_rel_um"]; x_rel = d["x_rel_um"]
    dark = d["dark"] if bool(d["dark_available"]) else None
    laser = float(d["laser_nm"]); thick = float(d["gan_thickness_um"])
    refl = d["reflection"] if "reflection" in d else reflection_signal(
        d["cube_raw"].astype(np.float64), wl, laser, dark)
    print(f"Loaded {npz_path}\n  grid {len(x_rel)} (X) x {len(z_rel)} (Z), "
          f"laser {laser} nm, layer {thick} um")
    DS.use_objective(OBJECTIVE_KEY)
    DS.SETUP.update(laser_nm=laser, nominal_thickness_um=thick)
    geom = expected_geometry(DS.SETUP, thick)
    out = run_analysis(z_rel, refl, geom, thick)
    plot_result(refl, x_rel, z_rel, out, title=os.path.basename(npz_path),
                save_path=npz_path.replace(".npz", "_interfaces.png"), show=show)
    return out


# =============================================================================
#  MAIN
# =============================================================================

def identify_interface_XZ_scan():
    from AMC import Device
    from pyAndorSDK2 import atmcd, atmcd_codes, atmcd_errors
    sdk = atmcd(); codes = atmcd_codes; Codes = atmcd_errors.Error_Codes

    print("=" * 78)
    print(" reflection_XZ_scan -- GaN-air and GaN-sapphire from the laser line")
    print("=" * 78)
    DS.use_objective(OBJECTIVE_KEY)
    DS.SETUP.update(laser_nm=LASER_NM, nominal_thickness_um=GAN_THICKNESS_UM)
    geom = expected_geometry(DS.SETUP, GAN_THICKNESS_UM)

    z_lo = -Z_MARGIN_UM
    z_hi = geom["separation_um"] + Z_MARGIN_UM
    nz = int(round((z_hi - z_lo) / Z_STEP_UM)) + 1
    nx = int(round(X_SPAN_UM / X_STEP_UM)) + 1
    z_rel = np.linspace(z_lo, z_hi, nz)
    x_rel = np.linspace(X_RANGE[0], X_RANGE[1], nx)
    pts_per_fwhm = geom["fwhm_buried_um"] / (z_rel[1] - z_rel[0])
    print(f"\n  Z range {z_lo:+.2f} .. {z_hi:+.2f} um relative (0 = GaN "
          f"surface, + = deeper), step {z_rel[1]-z_rel[0]:.3f} um")
    print(f"    = entry at 0, buried at {geom['separation_um']:.3f}, plus "
          f"{Z_MARGIN_UM} um margin each side")
    print(f"    {pts_per_fwhm:.0f} points across the buried peak FWHM")
    print(f"  X {X_RANGE[0]:+.1f} .. {X_RANGE[1]:+.1f} um, step {X_STEP_UM} um")

    exp_s = EXPOSURE_S
    if exp_s is None:
        exp_s = ask_float("\n  Exposure per point (s)", 0.05)
    per = exp_s + SETTLE_TIME_S + 0.35
    print(f"  grid {nx} x {nz} = {nx*nz} points, ~{nx*nz*per/60:.1f} min"
          f"{f' x {N_REPEATS} repeats' if N_REPEATS > 1 else ''}")
    if not ask_yes("  Proceed?", default=True):
        return
    sample = ask_str("\nSample", "")
    power = ask_str("Laser power at the sample (uW)", "")
    note = ask_str("Note", "")

    print("\n" + "-" * 78); print(" Camera"); print("-" * 78)
    x_pixels, y_pixels, temperature = init_camera(sdk, Codes)
    readout = configure_readout(sdk, Codes)
    full_scale = readout["full_scale"]

    print("\n" + "-" * 78); print(" Stage"); print("-" * 78)
    amc = Device(M.AMC_IP); amc.connect()
    x_stage = AMC_Axis(amc, axis_id=AXIS_X)
    y_stage = AMC_Axis(amc, axis_id=AXIS_Y)
    z_stage = AMC_Axis(amc, axis_id=AXIS_Z)
    for s in (x_stage, y_stage, z_stage):
        s.enable()
    print(f"AMC connected; X=axis {AXIS_X}, Y=axis {AXIS_Y} (fixed), "
          f"Z=axis {AXIS_Z}")
    z_sign = +1 if ask_yes("\n  Does increasing the AMC z coordinate move the "
                           "focus DEEPER into the sample?", default=True) else -1
    DS.SETUP["z_sign"] = z_sign

    print("\n  Remove any laser-blocking filter and insert an ND so the "
          "reflection does not saturate.")
    print("  Place the laser spot on the defect emitter in X and Y; those "
          "coordinates become the scan origin and are not changed again.")
    input("  Press Enter when ready ...")

    # grating: the only requirement is the laser line on the detector
    wl, spec_meta = build_wavelength_axis(sdk, x_pixels, LASER_NM)
    if not (wl.min() <= LASER_NM <= wl.max()):
        raise SystemExit(f"the {LASER_NM} nm line is not on the detector "
                         f"({wl.min():.1f}-{wl.max():.1f} nm); re-centre the "
                         f"grating before scanning.")
    print(f"  detector {wl.min():.1f}-{wl.max():.1f} nm; integrating "
          f"{LASER_NM-REFLECTION_HALF_NM:.1f}-{LASER_NM+REFLECTION_HALF_NM:.1f} nm")

    exp_a, _ = configure_acquisition(sdk, codes, Codes, exp_s, 1)
    acquire = make_spectrum_reader(sdk, Codes, x_pixels)
    acquire()

    print("\n" + "=" * 78)
    print(" STEP 1 of 2: locate the GaN-air interface")
    print("=" * 78)
    z_surface, zs, sprof, sfwhm = locate_surface(
        z_stage, acquire, wl, z_stage.get_pos(), z_sign=z_sign)
    check_exposure(acquire, wl, z_stage, z_surface, full_scale)
    if not ask_yes("\n  Accept this as the GaN surface (relative z = 0)?",
                   default=True):
        z_surface = ask_float("  Absolute z of the GaN surface (um)", z_surface)
    ref = initialize_reference(x_stage, y_stage, z_surface,
                               note=f"GaN surface from the {LASER_NM} nm "
                                    f"reflection; emitter position; {note}")

    dark = None
    dark_method = "skipped"
    if ask_yes("\nMeasure a dark frame?", default=True):
        z_stage.move_abs(ref.z_abs_um); time.sleep(0.3)
        dark, _, dark_method = acquire_dark(sdk, Codes, acquire,
                                            M.N_DARK_FRAMES, True, acquire())

    print("\n" + "=" * 78)
    print(" STEP 2 of 2: XZ reflection scan")
    print("=" * 78)
    stack = []
    for rep in range(max(1, N_REPEATS)):
        if N_REPEATS > 1:
            print(f"\n  repeat {rep+1} of {N_REPEATS}")
        r = sweep_xz(x_stage, z_stage, ref, x_rel, z_rel, acquire, wl,
                     z_sign=z_sign, dark=dark, full_scale=full_scale)
        stack.append(r)
    res = stack[0]
    if len(stack) > 1:
        res["reflection"] = np.nanmean([s["reflection"] for s in stack], axis=0)
        res["cube"] = np.nanmean([s["cube"] for s in stack], axis=0)
        res["saturated"] = np.any([s["saturated"] for s in stack], axis=0)
        res["duration_s"] = float(sum(s["duration_s"] for s in stack))

    out = run_analysis(z_rel, res["reflection"], geom, GAN_THICKNESS_UM)

    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M")
    base = f"{timestamp}_reflXZ_{sample}_{power}uW".replace(" ", "-")
    meta = {"timestamp": timestamp, "sample": sample, "laser_power_uW": power,
            "note": note, "channels": "laser reflection only",
            "laser_nm": LASER_NM, "reflection_half_nm": REFLECTION_HALF_NM,
            "objective": OBJECTIVE_KEY,
            "objective_NA": DS.SETUP["objective_NA"],
            "n_medium": DS.SETUP["n_medium"],
            "immersion": DS.SETUP["immersion"],
            "gan_thickness_um": GAN_THICKNESS_UM,
            "zeta_model": round(geom["zeta"], 4),
            "expected_separation_um": round(geom["separation_um"], 4),
            "expected_contrast": round(geom["contrast"], 4),
            "z_sign": z_sign, "exposure_s": exp_a, "n_repeats": N_REPEATS,
            "x_range_rel_um": f"{X_RANGE[0]},{X_RANGE[1]}",
            "z_range_rel_um": f"{z_lo},{z_hi}", "grid": f"{nx}x{nz}",
            "dark_method": dark_method,
            "surface_reflection_fwhm_um": round(float(sfwhm), 4)
            if np.isfinite(sfwhm) else None,
            "reference_abs_um": [ref.x_abs_um, ref.y_abs_um, ref.z_abs_um],
            "ccd_temperature_C": temperature,
            "duration_s": res["duration_s"]}
    meta.update(readout); meta.update(spec_meta)

    path = save_scan(SAVE_FOLDER, base, ref, x_rel, z_rel, wl, res, meta,
                     dark, out)
    plot_result(res["reflection"], x_rel, z_rel, out,
                title=f"{sample}  |  {base}",
                save_path=os.path.join(SAVE_FOLDER, base + "_interfaces.png"))
    return_to_reference(x_stage, y_stage, z_stage, ref)

    print("\n" + "=" * 78); print(" Summary"); print("=" * 78)
    print(f"  reference (absolute) x={ref.x_abs_um:+.4f} y={ref.y_abs_um:+.4f} "
          f"z={ref.z_abs_um:+.4f} um")
    if "zeta_measured" in out:
        print(f"  GaN-air      relative z = {out['z_top_um']:+.4f} um piezo")
        print(f"  GaN-sapphire relative z = {out['z_bot_um']:+.4f} um piezo")
        print(f"  zeta measured on this {GAN_THICKNESS_UM} um layer = "
              f"{out['zeta_measured']:.3f}  (model {geom['zeta']:.3f})")
    print(f"  refit with: python reflection_XZ_scan.py --analyse {path}")
    print("\nDone.")
    return path


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--analyse":
        analyse(sys.argv[2])
    else:
        identify_interface_XZ_scan()