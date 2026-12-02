"""Model and remove the scattered light from GHOST echellograms.

Original code written by Claude, under direction from Chris Simpson
with training on a number of GHOST flats and science frames.

Main entry point
----------------
    remove_scattered_light(ad, ...)

``ad`` is an AstroData-like object: for each extension ``ext`` in
``ad``, ``ext.data`` is the SCI plane (electrons), ``ext.mask`` the DQ
plane, in which the UNILLUMINATED bit (64) marks the inter-order pixels,
and (optionally) ``ext.variance`` the VAR plane.  The scattered-light
model is subtracted from ``ext.data`` in place and (optionally) attached
as ``ext.SCATTER``.  Memory: besides the input planes, about one float32
and five boolean copies of the image (plus ``ext.SCATTER`` if attached).

Method
------
1. Usable inter-order pixels: unilluminated pixels that are far enough
   from every order for the halo of that order to be negligible.  The
   halo h(d) (fraction of the adjacent order's mean flux at distance d)
   was measured from the S20250827S0242 GCAL flats in 512-px bands of y;
   the exclusion margin for an order of mean flux F is the smallest d
   with F*h(d) < t (default t = 2 e-).  Where the margins swallow a
   whole (narrow) gap, its central pixels are kept and the predicted
   halo is subtracted from them.  Arm-specific exclusions: untraced
   orders below the lowest traced order (blue 105-200 px, red 0-250 px
   below it) and, in the red, everything above the topmost order (extra
   light there).  Bad pixels (any DQ bit other than UNILLUMINATED) are
   excluded.
2. Robust samples: sigma-clipped medians of the usable pixels in boxes
   of 64x16 unbinned px; the clipping sigma and the errors are max(MAD,
   sqrt(VAR)).
3. Upper limits: in 64x64 unbinned-px boxes, the smaller of (2nd
   percentile of the illuminated pixels + 2.5 x their noise) and (median
   of the illuminated pixels + 2.5 x its standard error).  The scattered
   light cannot exceed the light inside the orders; this stops the
   surface running away where there are few inter-order pixels (e.g. top
   of the blue arm).
4. Surface: tensor-product cubic B-spline with a second-difference
   penalty (P-spline), fitted by weighted penalised least squares; upper
   limits that are violated are added iteratively as constraints.  The
   number of segments and the penalty are chosen by 5-fold spatial-block
   cross-validation unless given.
5. Unflagged bad pixels, columns and rows: iterative sigma-clipping of
   the residuals from the current model, z = (data - halo - model) /
   sqrt(VAR), rescaled by their robust sigma in the usable pixels.
   Usable pixels with |z| > k and illuminated pixels with z < -k are
   rejected, as are column (row) segments of 256 unbinned px whose
   median z deviates from those of the neighbouring columns (rows) by
   more than k times the robust sigma of these deviations.  Steps 2-4
   are repeated without the rejected pixels until the rejected set no
   longer changes.

All lengths are defined in unbinned pixels and converted with the
binning of the data, so the same code works for unbinned flats and
binned science frames (e.g. 2x8).

"""
import warnings

import numpy as np
from scipy.interpolate import BSpline

from gempy.utils import logutils

log = logutils.get_logger(__name__)

# -------------------------------------------------------------- lookups
# Halo profiles h(d) [fraction of the adjacent order's mean flux per
# pixel] at distances _HALO_D (unbinned px along y), in bands of
# _HALO_BAND unbinned rows (band 0 = bottom).  Measured from the
# S20250827S0242 flats (non-increasing envelope of the median excess
# over the gap centre).
_HALO_BAND = 512
_HALO_D = np.array([1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85, 120])
# fmt: off
_HALO = {
    'blue': np.array([
        [2.08e-03, 1.45e-03, 1.14e-03, 9.97e-04, 7.01e-04,
         5.73e-04, 4.07e-04, 2.05e-04, 7.66e-05, 5.29e-05,
         5.29e-05, 4.78e-05, 3.73e-05, 2.70e-05, 1.57e-05],
        [2.06e-03, 1.51e-03, 1.21e-03, 1.04e-03, 7.91e-04,
         6.27e-04, 4.43e-04, 2.90e-04, 1.51e-04, 1.51e-04,
         1.51e-04, 1.51e-04, 1.51e-04, 1.51e-04, 1.51e-04],
        [2.14e-03, 1.53e-03, 1.15e-03, 9.44e-04, 6.94e-04,
         5.43e-04, 3.16e-04, 1.73e-04, 4.48e-05, 4.36e-05,
         0, 0, 0, 0, 0],
        [2.33e-03, 1.59e-03, 1.15e-03, 9.09e-04, 6.30e-04,
         4.39e-04, 2.62e-04, 1.39e-04, 5.92e-05, 7.94e-06,
         0, 0, 0, 0, 0],
        [2.58e-03, 1.63e-03, 1.15e-03, 8.97e-04, 6.32e-04,
         4.13e-04, 1.90e-04, 8.46e-05, 9.94e-06, 0,
         0, 0, 0, 0, 0],
        [2.50e-03, 1.33e-03, 8.86e-04, 6.66e-04, 4.23e-04,
         2.22e-04, 1.01e-04, 4.53e-05, 1.54e-05, 3.42e-06,
         4.94e-07, 3.73e-08, 0, 0, 0],
        [2.50e-03, 1.33e-03, 8.86e-04, 6.66e-04, 4.23e-04,
         2.22e-04, 1.01e-04, 4.53e-05, 1.54e-05, 3.42e-06,
         4.94e-07, 3.73e-08, 0, 0, 0],
        [2.50e-03, 1.33e-03, 8.86e-04, 6.66e-04, 4.23e-04,
         2.22e-04, 1.01e-04, 4.53e-05, 1.54e-05, 3.42e-06,
         4.94e-07, 3.73e-08, 0, 0, 0],
        [2.50e-03, 1.33e-03, 8.86e-04, 6.66e-04, 4.23e-04,
         2.22e-04, 1.01e-04, 4.53e-05, 1.54e-05, 3.42e-06,
         4.94e-07, 3.73e-08, 0, 0, 0],
    ]),
    'red': np.array([
        [1.57e-03, 1.25e-03, 1.02e-03, 8.15e-04, 6.01e-04,
         4.42e-04, 3.26e-04, 2.34e-04, 1.57e-04, 8.20e-05,
         4.33e-05, 9.03e-06, 0, 0, 0],
        [1.57e-03, 1.25e-03, 1.02e-03, 8.15e-04, 6.01e-04,
         4.42e-04, 3.26e-04, 2.34e-04, 1.57e-04, 8.20e-05,
         4.33e-05, 9.03e-06, 0, 0, 0],
        [1.41e-03, 9.58e-04, 6.51e-04, 4.96e-04, 2.60e-04,
         1.22e-04, 1.22e-04, 0, 0, 0,
         0, 0, 0, 0, 0],
        [1.49e-03, 1.10e-03, 7.97e-04, 5.79e-04, 3.64e-04,
         2.56e-04, 2.56e-04, 2.56e-04, 2.56e-04, 1.71e-04,
         1.09e-04, 5.98e-05, 2.69e-05, 9.40e-06, 1.63e-06],
        [1.57e-03, 1.24e-03, 9.96e-04, 7.85e-04, 5.77e-04,
         4.05e-04, 2.89e-04, 1.63e-04, 8.50e-05, 5.51e-05,
         0, 0, 0, 0, 0],
        [1.58e-03, 1.27e-03, 1.04e-03, 8.45e-04, 6.25e-04,
         4.79e-04, 3.63e-04, 2.12e-04, 1.11e-04, 4.59e-05,
         4.59e-05, 0, 0, 0, 0],
        [1.67e-03, 1.37e-03, 1.17e-03, 9.83e-04, 7.40e-04,
         5.90e-04, 4.58e-04, 3.22e-04, 2.03e-04, 1.09e-04,
         4.06e-05, 4.06e-05, 0, 0, 0],
        [2.00e-03, 1.54e-03, 1.26e-03, 1.07e-03, 8.24e-04,
         6.41e-04, 4.81e-04, 3.71e-04, 2.48e-04, 1.25e-04,
         5.25e-05, 1.81e-05, 1.81e-05, 0, 0],
        [3.74e-03, 2.54e-03, 1.93e-03, 1.59e-03, 1.09e-03,
         8.08e-04, 5.87e-04, 4.58e-04, 3.39e-04, 2.19e-04,
         1.29e-04, 6.29e-05, 2.91e-05, 0, 0],
        [1.19e-02, 8.34e-03, 6.10e-03, 4.66e-03, 2.88e-03,
         1.90e-03, 1.20e-03, 7.62e-04, 5.18e-04, 3.21e-04,
         1.98e-04, 9.58e-05, 4.12e-05, 1.83e-05, 0],
        [4.86e-02, 4.01e-02, 3.38e-02, 2.91e-02, 2.21e-02,
         1.73e-02, 1.24e-02, 8.44e-03, 5.49e-03, 2.91e-03,
         1.43e-03, 6.39e-04, 2.76e-04, 6.24e-05, 0],
        [1.19e-01, 1.06e-01, 9.78e-02, 9.12e-02, 7.90e-02,
         7.03e-02, 5.98e-02, 4.95e-02, 4.07e-02, 3.02e-02,
         2.22e-02, 1.53e-02, 9.03e-03, 3.55e-03, 0],
        [1.19e-01, 1.06e-01, 9.78e-02, 9.12e-02, 7.90e-02,
         7.03e-02, 5.98e-02, 4.95e-02, 4.07e-02, 3.02e-02,
         2.22e-02, 1.53e-02, 9.03e-03, 3.55e-03, 0],
    ]),
}

# Arm-specific settings, in unbinned pixels.
#   max_margin : cap on the exclusion margin (blue: the flat tail of one
#       band profile would otherwise give >100 px margins; red: the
#       strong halo of the top orders needs up to ~110 px)
#   bottom_exclude : (d1, d2) rows d1..d2 below the lowest illuminated
#       pixel of each column are excluded (untraced faint orders below
#       the lowest traced order)
#   exclude_above_top : exclude everything above the topmost illuminated
#       pixel (red: extra light there).  In the blue flat these pixels
#       are a good constraint (flat at ~8 e-), but in the
#       (dark-uncorrected) 2x8 science frame S0096 the background rolls
#       off steeply in the top ~50 rows; for such frames pass
#       arm_params={'exclude_above_top': True}.
ARM_PARAMS = {
    'blue': dict(
        max_margin=30, bottom_exclude=(105, 200), exclude_above_top=False
    ),
    'red': dict(
        max_margin=110, bottom_exclude=(0, 250), exclude_above_top=True
    ),
}


def halo_table(arm, ybin=1, dmax=120):
    """Halo profile per y band, resampled to binned rows.

    Returns (table, band): table[b, d-1] is the halo fraction at a
    distance of d binned rows from the order edge, for band b of height
    ``band`` binned rows.  A binned pixel at distance d is assigned the
    halo of its nearest unbinned row, ybin*(d-1)+1 (conservative: the
    binned illumination mask is already 0..ybin-1 px wider than the true
    one).
    """
    nodes = _HALO[arm]
    d_unb = ybin * np.arange(dmax // ybin) + 1
    table = np.array(
        [np.interp(d_unb, _HALO_D, row, right=0.0) for row in nodes]
    )
    return table, max(_HALO_BAND // ybin, 1)


# ---------------------------------------------------------------- masks
def _runs(v):
    """Start, end (exclusive) of the True runs in a 1D boolean array."""
    dv = np.diff(np.r_[0, v.astype(np.int8), 0])
    return np.where(dv == 1)[0], np.where(dv == -1)[0]


def usable_mask(data, unill, bad, halo, band, t=2.0,
    min_margin=2, max_margin=None, bottom_exclude=None,
    exclude_above_top=False, min_keep=3, min_keep_frac=0.3):
    """Unilluminated pixels far enough from every order (halo < t).

    The predicted halo is subtracted IN PLACE from ``data`` at the usable
    pixels; the subtracted values are returned (in column-major order of
    ``use``) so it can be restored with ``data.T[use.T] += hv``.

    Parameters
    ----------
    data : 2D float array (modified in place)
    unill : 2D bool, True for inter-order (unilluminated) pixels
    bad : 2D bool, bad pixels (excluded, and ignored in the mean flux of
        the orders)
    halo : (nband, dmax) halo fraction vs distance (rows) for each band
        of ``band`` rows
    t : float, maximum acceptable predicted halo (e-)
    min_margin, max_margin : bounds on the margin (rows)
    bottom_exclude : (d1, d2) or None, exclude rows d1..d2 below the
        lowest illuminated pixel of each column
    exclude_above_top : exclude everything above the topmost illuminated
        pixel of each column
    min_keep, min_keep_frac : if the margins leave < min_keep rows of a
        gap bounded by two orders, keep its central max(min_keep,
        min_keep_frac*width) rows instead (their predicted halo is
        subtracted)

    Returns
    -------
    use : 2D bool, usable pixels
    hv : 1D float32, predicted halo at the usable pixels, column-major
        order

    """
    ny, nx = data.shape
    use = np.zeros((ny, nx), bool)
    hv = []
    nband, dmax = halo.shape

    def hrow(yedge):
        return halo[min(max(yedge, 0) // band, nband - 1)]

    def margin(F, h):
        k = np.where(F * h < t)[0]
        m = (k[0] + 1) if len(k) else dmax
        m = max(m, min_margin)
        return m if max_margin is None else min(m, max_margin)

    for x in range(nx):
        u = unill[:, x]
        ist, ien = _runs(~u)  # orders
        if len(ist) == 0:
            continue
        col = data[:, x]  # view
        good = ~bad[:, x]
        cs = np.r_[0.0, np.cumsum(np.where(good, col, 0), dtype=np.float64)]
        cn = np.r_[0, np.cumsum(good)]
        Fo = (cs[ien] - cs[ist]) / np.maximum(
            cn[ien] - cn[ist], 1
        )  # mean flux of the good order pixels
        hcol = np.zeros(ny, np.float32)
        ust, uen = _runs(u)  # gaps
        for s, e in zip(ust, uen):
            yy = np.arange(s, e)
            ok = np.ones(e - s, bool)
            hp = np.zeros(e - s)
            jb = np.where(ien == s)[0]  # order below the gap
            ja = np.where(ist == e)[0]  # order above the gap
            for j, F, dd, h in (
                (jb, Fo[jb[0]] if len(jb) else 0, yy - (s - 1), hrow(s - 1)),
                (ja, Fo[ja[0]] if len(ja) else 0, e - yy, hrow(e)),
            ):
                if len(j):
                    ok &= dd >= margin(F, h)
                    hp += F * np.where(
                        dd <= dmax, h[np.clip(dd, 1, dmax) - 1], 0
                    )
            if (len(jb) and len(ja) and ok.sum() < min_keep and (e - s) >= min_keep):
                k = max(min_keep, int(min_keep_frac * (e - s)))
                c0 = (s + e) // 2 - k // 2
                ok[:] = False
                ok[c0 - s:c0 - s + k] = True
            use[s:e, x] = ok
            hcol[s:e] = hp
        if bottom_exclude:
            d1, d2 = bottom_exclude
            use[max(ist[0] - d2, 0):max(ist[0] - d1, 0), x] = False
        if exclude_above_top:
            use[ien[-1]:, x] = False
        sel = use[:, x]
        sel &= good
        h = hcol[sel]
        col[sel] -= h
        hv.append(h)
    return use, (np.concatenate(hv) if hv else np.zeros(0, np.float32))


def _robust_sigma(a):
    a = a[np.isfinite(a)]
    return 1.4826 * np.median(np.abs(a - np.median(a))) if a.size else np.nan


def _segment_outliers(z, block, k, nb=8, nmin=5):
    """Sigma-clip column segments of the normalised-residual image z.

    z is NaN where not used.  For each block of ``block`` rows, the
    median of z in each column (from >= nmin pixels) is compared with
    the running median of the 2*nb+1 neighbouring column medians;
    segments deviating by more than k times the robust sigma of these
    deviations (over the block) are rejected.  Apply to z.T for row
    segments.  Returns a boolean mask of the rejected pixels.
    """
    ny, nx = z.shape
    bad = np.zeros((ny, nx), bool)
    if nx < 2 * nb + 2:
        return bad
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for y0 in range(0, ny, block):
            zb = z[y0:y0 + block]
            cm = np.nanmedian(zb, axis=0)
            cm[np.sum(np.isfinite(zb), axis=0) < nmin] = np.nan
            pad = np.pad(cm, nb, mode='constant', constant_values=np.nan)
            ref = np.nanmedian(
                np.lib.stride_tricks.sliding_window_view(pad, 2 * nb + 1),
                axis=1,
            )
            dev = cm - ref
            sig = _robust_sigma(dev)
            if np.isfinite(sig) and sig > 0:
                bad[y0:y0 + block, np.abs(dev) > k * sig] = True
    return bad


def find_outliers(
    img, surf, var, use, ill, k=5.0, col_block=256, row_block=256, chunk=256
):
    """Reject unflagged bad pixels and column and row segments.

    The residuals from the current scattered-light model are
    sigma-clipped.

    Parameters
    ----------
    img : data - predicted halo
    surf : PSurface, the current scattered-light model (evaluated in
        strips of ``chunk`` rows)
    var : variance
    use : usable inter-order pixels (residuals ~ noise there)
    ill : good illuminated pixels (signal >= 0, so only large negative
        residuals are outliers)
    k : clipping threshold (sigma)
    col_block, row_block : length (px) of the column / row segments
        tested

    The normalised residuals z = (img - model) / sqrt(var) are rescaled
    by their robust sigma over the usable pixels (so excess scatter,
    e.g. flat-field structure, is allowed for).  Rejected:

    * usable pixels with |z| > k, illuminated pixels with z < -k;
    * column and row segments whose median z deviates from that of their
      neighbours by > k robust sigma.

    """
    ny, nx = img.shape
    z = np.empty((ny, nx), np.float32)  # the only full-size float array
    for y0 in range(0, ny, chunk):
        sl = slice(y0, min(y0 + chunk, ny))
        np.subtract(
            img[sl], surf.rows(sl.start, sl.stop), out=z[sl], casting='unsafe'
        )
        z[sl] /= np.sqrt(np.maximum(var[sl], 1e-6))
    f = _robust_sigma(z[::4][use[::4]])
    z /= f if np.isfinite(f) and f > 0 else 1.0
    bad = np.empty((ny, nx), bool)
    for y0 in range(0, ny, chunk):
        sl = slice(y0, min(y0 + chunk, ny))
        zs, us = z[sl], use[sl]
        bad[sl] = (us & (np.abs(zs) > k)) | (ill[sl] & (zs < -k))
        zs[~us | bad[sl]] = np.nan  # z now holds only the good usable pixels
    bad |= _segment_outliers(z, col_block, k)  # columns
    bad |= _segment_outliers(z.T, row_block, k).T  # rows
    return bad


# -------------------------------------------------------------- samples
def _boxes(a, bx, by):
    ny, nx = a.shape
    NY, NX = ny // by, nx // bx
    return (
        a[: NY * by, : NX * bx]
        .reshape(NY, by, NX, bx)
        .transpose(0, 2, 1, 3)
        .reshape(NY, NX, by * bx)
    )


def _strips(ny, by, chunk):
    """Row slices of whole boxes of height by, ~``chunk`` rows each."""
    nb = max(chunk // by, 1)
    NY = ny // by
    return [slice(j * by, min(j + nb, NY) * by) for j in range(0, NY, nb)]


def box_stats(img, mask, var, bx, by, nmin=10, clip=3.0, niter=3, chunk=256):
    """Sigma-clipped median of img[mask] in bx x by boxes.

    The clipping sigma is max(MAD, sqrt(median VAR)).  Computed in
    strips of ~chunk rows.  Returns x, y (mean position of the pixels
    used), value, error, n.

    """
    nx = img.shape[1] // bx * bx
    dy = np.repeat(np.arange(by, dtype=np.float32), bx)
    dx = np.tile(np.arange(bx, dtype=np.float32), by)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for sl in _strips(img.shape[0], by, chunk):
            a = np.where(
                _boxes(mask[sl, :nx], bx, by),
                _boxes(img[sl, :nx], bx, by),
                np.float32(np.nan),
            )
            fin = np.isfinite(a)
            sv = np.sqrt(
                np.clip(
                    np.nanmedian(
                        np.where(fin, _boxes(var[sl, :nx], bx, by), np.nan),
                        axis=2, keepdims=True,
                    ),
                    0,None,
                )
            )
            for _ in range(niter):
                med = np.nanmedian(a, axis=2, keepdims=True)
                d = np.abs(a - med)
                sig = np.fmax(1.4826 * np.nanmedian(d, axis=2, keepdims=True), sv)
                a[d > clip * np.maximum(sig, 1e-3)] = np.nan
            fin = np.isfinite(a)
            n = fin.sum(axis=2)
            val = np.nanmedian(a, axis=2)
            sig = np.fmax(
                1.4826 * np.nanmedian(np.abs(a - val[..., None]), axis=2),
                sv[..., 0],
            )
            err = 1.2533 * sig / np.sqrt(np.maximum(n, 1))
            NY, NX = a.shape[:2]
            ym = (
                sl.start
                + np.arange(NY)[:, None] * by
                + np.einsum('ijk,k->ij', fin, dy) / n
            )
            xm = (
                np.arange(NX)[None, :] * bx
                + np.einsum('ijk,k->ij', fin, dx) / n
            )
            k = n >= nmin
            out.append((xm[k], ym[k], val[k], np.maximum(err[k], 0.05), n[k]))
    return tuple(np.concatenate(c) for c in zip(*out))


def upper_limits(
    img, ill, var, bx, by, pct=2.0, nsig=2.5, med_nsig=2.5, nmin=50, chunk=256
):
    """Upper limits on the scattered light from the illuminated pixels.

    In bx x by boxes, the smaller of (pct percentile + nsig x the noise
    of the faintest pixels) and (median + med_nsig x its standard
    error). Computed in strips of ~chunk rows.
    """
    nx = img.shape[1] // bx * bx
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for sl in _strips(img.shape[0], by, chunk):
            m = _boxes(ill[sl, :nx], bx, by)
            a = np.where(m, _boxes(img[sl, :nx], bx, by), np.float32(np.nan))
            n = m.sum(axis=2)
            sv = np.where(
                m,
                np.sqrt(np.clip(_boxes(var[sl, :nx], bx, by), 0, None)),
                np.float32(np.nan),
            )
            u = np.nanpercentile(a, pct, axis=2) + nsig * np.nanpercentile(
                sv, 10, axis=2
            )
            med = np.nanmedian(a, axis=2)
            se = (1.2533 * 1.4826 *
                  np.nanmedian(np.abs(a - med[..., None]), axis=2)
                  / np.sqrt(np.maximum(n, 1)))
            u = np.minimum(u, med + med_nsig * se)
            NY, NX = m.shape[:2]
            yc, xc = np.mgrid[0:NY, 0:NX]
            k = (n >= nmin) & np.isfinite(u)
            out.append(((xc[k] + 0.5) * bx - 0.5,
                        sl.start + (yc[k] + 0.5) * by - 0.5, u[k]))
    return tuple(np.concatenate(c) for c in zip(*out))


# -------------------------------------------------------------- surface
def _bspline_basis(x, lo, hi, nseg, k=3):
    """Cubic B-spline basis on [lo, hi] with nseg equal segments.

    Returns a (len(x), nseg+k) matrix.
    """
    dx = (hi - lo) / nseg
    t = lo + dx * np.arange(-k, nseg + k + 1)
    nb = len(t) - k - 1
    xc = np.clip(np.asarray(x, float), lo, hi - 1e-9)
    B = np.empty((len(xc), nb))
    for j in range(nb):
        c = np.zeros(nb)
        c[j] = 1
        B[:, j] = BSpline(t, c, k, extrapolate=False)(xc)
    return np.nan_to_num(B)


def _diff_penalty(n, order=2):
    D = np.diff(np.eye(n), n=order, axis=0)
    return D.T @ D


class PSurface:
    """Penalised tensor-product spline surface.

    f(x, y) = sum_ij C_ij Bx_i(x) By_j(y)
    penalised by second differences of C.

    Parameters
    ----------x
    shape : (ny, nx) of the image
    nseg_x, nseg_y : number of spline segments
    lam : penalty weight
    """
    def __init__(self, shape, nseg_x, nseg_y, lam=1.0):
        self.ny, self.nx = shape
        self.nsx, self.nsy, self.lam = nseg_x, nseg_y, lam
        self.nq = 0
        self.coef = None
        self.n_active = 0
        self._cache = None

    def design(self, x, y):
        Bx = _bspline_basis(x, -0.5, self.nx - 0.5, self.nsx)
        By = _bspline_basis(y, -0.5, self.ny - 0.5, self.nsy)
        A = (By[:, :, None] * Bx[:, None, :]).reshape(len(x), -1)
        return A

    def fit(self, x, y, v, err, ux=None, uy=None, uv=None, u_err=1.0, max_iter=20):
        """Weighted penalised least squares, with upper limits.

        Upper limits (ux, uy, uv) that the surface exceeds by more than
        0.5*u_err are added, iteratively, as data points at the limit.
        """
        self._cache = None
        w2 = 1.0 / err**2
        nbx, nby = self.nsx + 3, self.nsy + 3
        P = self.lam * (
            np.kron(np.eye(nby), _diff_penalty(nbx))
            + np.kron(_diff_penalty(nby), np.eye(nbx))
        )
        P = np.pad(P, ((0, self.nq), (0, self.nq)))
        AtA, Atb = np.zeros_like(P), np.zeros(len(P))
        for i in range(0, len(v), self.CHUNK):  # normal equations in chunks of samples
            c = slice(i, i + self.CHUNK)
            A = self.design(x[c], y[c])
            Aw = A * w2[c, None]
            AtA += Aw.T @ A
            Atb += Aw.T @ v[c]
        if uv is None or len(uv) == 0:
            self.coef = np.linalg.solve(AtA + P, Atb)
            return self
        Au = self.design(ux, uy)
        uerr = np.broadcast_to(np.asarray(u_err, float), np.shape(uv))
        active = np.zeros(len(uv), bool)
        for _ in range(max_iter):
            M, b = AtA + P, Atb.copy()
            if active.any():
                Aa, wa = Au[active], 1.0 / uerr[active] ** 2
                M = M + (Aa * wa[:, None]).T @ Aa
                b = b + (Aa * wa[:, None]).T @ uv[active]
            self.coef = np.linalg.solve(M, b)
            new = (Au @ self.coef > uv + 0.5 * uerr) & ~active
            if not new.any():
                break
            active |= new
        self.n_active = int(active.sum())
        return self

    CHUNK = 8192

    def __call__(self, x, y):
        x, y = np.atleast_1d(x), np.atleast_1d(y)
        return (
            np.concatenate(
                [
                    self.design(x[i:i + self.CHUNK], y[i:i + self.CHUNK])
                    @ self.coef
                    for i in range(0, len(x), self.CHUNK)
                ]
            )
            if len(x)
            else np.zeros(0)
        )

    def rows(self, y0, y1):
        """The surface on image rows y0..y1-1 (float32)."""
        if self._cache is None:
            Bx = _bspline_basis(np.arange(self.nx), -0.5, self.nx - 0.5, self.nsx)
            By = _bspline_basis(np.arange(self.ny), -0.5, self.ny - 0.5, self.nsy)
            nc = (self.nsy + 3) * (self.nsx + 3)
            self._cache = (By, self.coef[:nc].reshape(self.nsy + 3, self.nsx + 3) @ Bx.T)  # (ny, nby), (nby, nx)
        By, CBx = self._cache
        out = (By[y0:y1] @ CBx).astype(np.float32)
        return out

    def image(self, out=None, subtract_from=None, chunk=256):
        """The surface on the full pixel grid (float32).

        Evaluated in strips of ``chunk`` rows.  If ``subtract_from`` is
        given, the surface is subtracted from that array in place (and
        also stored in ``out`` if given).  Returns ``out`` (or None),
        and the min and max of the surface.
        """
        if out is None and subtract_from is None:
            out = np.empty((self.ny, self.nx), np.float32)
        lo, hi = np.inf, -np.inf
        for y0 in range(0, self.ny, chunk):
            y1 = min(y0 + chunk, self.ny)
            m = self.rows(y0, y1)
            lo, hi = min(lo, m.min()), max(hi, m.max())
            if out is not None:
                out[y0:y1] = m
            if subtract_from is not None:
                subtract_from[y0:y1] -= m
        return out, (lo, hi)

    def offsets(self):
        return self.coef[-self.nq:] if self.nq else np.zeros(0)


def select_smoothing(shape, samples, limits, block, nsegs=(8, 12, 16, 24),
                     lams=(1, 10, 100), nfold=5, seed=1):
    """Choose (nseg, lam) by spatial-block cross-validation.

    The criterion is the minimum robust scatter (1.4826 x MAD) of the
    normalised residuals of the held-out samples (robust, so that a few
    strongly deviating samples cannot dominate the choice).  ``block`` =
    (bx, by) size of the CV blocks in pixels.
    """
    x, y, v, e = samples
    blk = (x // block[0]).astype(int) * 100000 + (y // block[1]).astype(int)
    ub = np.unique(blk)
    rng = np.random.default_rng(seed)
    fold = dict(zip(ub, rng.integers(0, nfold, len(ub))))
    f = np.array([fold[b] for b in blk])
    scores = {}
    for nseg in nsegs:
        for lam in lams:
            z = []
            for k in range(nfold):
                tr, te = f != k, f == k
                if not te.any():
                    continue
                s = PSurface(shape, nseg, nseg, lam).fit(
                    x[tr], y[tr], v[tr], e[tr], *limits
                )
                z.append((v[te] - s(x[te], y[te])) / e[te])
            z = np.concatenate(z)
            scores[nseg, lam] = 1.4826 * np.median(np.abs(z - np.median(z)))
            log.debug(
                f'   CV nseg {nseg:3d} lam {lam:6g}: '
                f'held-out robust sigma {scores[nseg, lam]:.3f}'
            )
    best = min(scores, key=scores.get)
    return best, scores


# --------------------------------------------------------------- driver
def _estimate_variance(data, unill_ok):
    """Fallback when there is no VAR plane.

    Read noise from adjacent-pixel differences in the inter-order
    pixels, plus Poisson noise of the data (assumed in electrons).
    """
    d = np.diff(np.where(unill_ok, data, np.nan), axis=0)
    d = d[np.isfinite(d)]
    rn2 = (
        (1.4826 * np.median(np.abs(d - np.median(d)))) ** 2 / 2
        if d.size > 100 else 1.0
    )
    return rn2 + np.clip(data, 0, None)


def remove_scattered_light(ad, unill, nseg=None, lam=None,
    threshold=2.0, box=(64, 16), limit_box=(64, 64), attach_model=True,
    arm_params=None, clip_sigma=5.0, max_iter=5, segment=256):
    """Model the scattered light in GHOST echellograms and subtract it.

    The scattered light is modelled with a smooth surface.

    Parameters
    ----------
    ad : AstroDataGhost
        the AstroData object to be corrected; the scattered light is subtracted
        in-place
    unill : array-like
        a boolean array flagging the inter-order pixels where the scattered
        light is measured
    nseg, lam : spline segments (per axis) and penalty; if either is
        None both are chosen by cross-validation (flats S0242: nseg 24,
        lam 1; 2x8 science S0096: nseg 12, lam 10)
    threshold : maximum acceptable predicted halo (e-) at a usable
        pixel; sets the exclusion margins
    box, limit_box : (x, y) sizes in UNBINNED pixels of the sample boxes
        and of the upper-limit boxes
    attach_model : attach the model as ``ext.SCATTER`` (float32)
    arm_params : dict overriding ARM_PARAMS[arm] (max_margin,
        bottom_exclude, exclude_above_top; unbinned px)
    clip_sigma : threshold for the iterative rejection of unflagged bad
        pixels, column and row segments
    max_iter : maximum number of fit / reject iterations
    segment : length (unbinned px) of the column and row segments tested
        for outliers

    Returns
    -------
    ad : the input object, with the scattered light subtracted from each
        extension's data.
    """
    arm = ad.arm()
    xbin, ybin = ad.detector_x_bin(), ad.detector_y_bin()
    par = dict(ARM_PARAMS[arm], **(arm_params or {}))

    # convert lengths from unbinned to binned pixels
    halo, band = halo_table(arm, ybin)
    max_margin = int(np.ceil(par['max_margin'] / ybin))
    be = par['bottom_exclude']
    bottom_exclude = (
        (be[0] // ybin, int(np.ceil(be[1] / ybin))) if be else None
    )
    min_margin = max(1, int(np.ceil(2 / ybin)))
    min_keep = max(1, int(np.ceil(3 / ybin)))
    bx, by = max(box[0] // xbin, 1), max(box[1] // ybin, 1)
    ubx, uby = max(limit_box[0] // xbin, 1), max(limit_box[1] // ybin, 1)
    nmin = max(10, bx * by // 50)
    cv_block = (max(512 // xbin, 1), max(512 // ybin, 1))
    col_block, row_block = max(segment // ybin, 8), max(segment // xbin, 8)

    data = ad[0].data
    shape = data.shape
    bad = np.zeros(shape, bool) if ad[0].mask is None else ad[0].mask.astype(bool)
    bad |= ~np.isfinite(data)
    if not unill.any():
        log.warning(
            'No unilluminated pixels flagged in the DQ plane: '
            'scattered light not removed'
        )
        return ad
    var = getattr(ad[0], 'variance', None)
    var = _estimate_variance(data, unill & ~bad) if var is None else var

    # usable pixels; the predicted halo is subtracted from them in
    # place (and restored at the end)
    use, hv = usable_mask(data, unill, bad, halo, band, t=threshold,
        min_margin=min_margin, max_margin=max_margin,
        bottom_exclude=bottom_exclude, exclude_above_top=par['exclude_above_top'],
        min_keep=min_keep)
    try:
        n_unill = unill.sum()
        ill = ~unill
        ill &= ~bad
        del unill, bad

        def fit(ns, lm, rej):
            x, y, v, e, _ = box_stats(
                data, use & ~rej, var, bx, by, nmin=nmin
            )
            limits = upper_limits(data, ill & ~rej, var, ubx, uby)
            surf = PSurface(shape, ns, ns, lm).fit(
                x, y, v, e, *limits
            )
            return surf, (x, y, v, e), limits

        def clip(ns, lm, rej):
            """Iterate fit and rejection until no change."""
            for it in range(max_iter):
                surf, samples, limits = fit(ns, lm, rej)
                new = find_outliers(data, surf, var, use, ill,
                    k=clip_sigma, col_block=col_block, row_block=row_block)
                log.debug(f'   clipping iteration {it + 1}: '
                          f'{new.sum()} pixels rejected')
                if np.array_equal(new, rej):
                    break
                rej = new
            else:
                surf, samples, limits = fit(ns, lm, rej)
            return surf, samples, limits, rej

        # iterative rejection of unflagged bad pixels / columns /
        # rows, with a provisional smoothing if none is given; then
        # choose the smoothing by cross-validation and iterate once
        # more with it
        rej = np.zeros_like(data, dtype=bool)
        ns, lm = (16, 1.0) if None in (nseg, lam) else (nseg, lam)
        surf, samples, limits, rej = clip(ns, lm, rej)
        if nseg is None or lam is None:
            (ns, lm), _ = select_smoothing(
                shape, samples, limits, cv_block
            )
            surf, samples, limits, rej = clip(ns, lm, rej)
        x, y, v, e = samples
        nuse, nrej = (use & ~rej).sum(), rej.sum()
        nrej_use, nrej_ill = (rej & use).sum(), (rej & ill).sum()
    finally:
        data.T[use.T] += hv  # restore the data at the usable pixels
    del use, ill, rej, hv

    # subtract the model in place (and keep it as an extension if
    # requested)
    model, (mlo, mhi) = surf.image(
        subtract_from=data,
        out=np.empty_like(data) if attach_model else None,
    )
    if attach_model:
        ad[0].SCATTER = model
    z = (v - surf(x, y)) / e
    rsig = 1.4826 * np.median(np.abs(z - np.median(z)))
    log.stdinfo(
        f'{len(v)} samples from {nuse} usable pixels '
        f'({100 * nuse / max(n_unill, 1):.1f}% of unilluminated); '
        f'{len(limits[2])} upper limits; '
        f'{nrej} unflagged bad pixels rejected '
        f'({nrej_use} usable, {nrej_ill} illuminated)'
    )
    log.stdinfo(
        f'Scattered light: nseg {ns}, lam {lm:g}, '
        f'robust sigma of normalised residuals {rsig:.2f}, '
        f'{surf.n_active} upper limits active, '
        f'model {mlo:.1f}..{mhi:.1f} e-'
    )
    return ad
