"""Direct along-track transfer spectra."""

from __future__ import annotations

import numpy as np


def _detrend(y: np.ndarray) -> np.ndarray:
    x = np.arange(y.size, dtype=float)
    return y - np.polyval(np.polyfit(x, y, 1), x)


def transfer_spectrum_T1(
    u_east: np.ndarray,
    u_north: np.ndarray,
    a_east: np.ndarray,
    a_north: np.ndarray,
    spacing_m: float,
    *,
    detrend: bool = True,
    taper: str | None = "hann",
    correct_window_power: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return positive wavenumbers and the direct one-dimensional transfer spectrum."""
    fields = [np.asarray(v, dtype=float).ravel() for v in (u_east, u_north, a_east, a_north)]
    if len({v.shape for v in fields}) != 1:
        raise ValueError("all velocity and acceleration series must have the same shape")
    if not np.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("spacing_m must be positive")
    n = fields[0].size
    if n < 8:
        raise ValueError("at least eight samples are required")
    if detrend:
        fields = [_detrend(v) for v in fields]
    if taper not in ("hann", "none", None):
        raise ValueError("use hann or none")
    w = np.ones(n) if taper == "none" else np.hanning(n)
    power = np.mean(w**2) if correct_window_power else 1.
    fields = [v * w for v in fields]
    ue, un, ae, an = [np.fft.rfft(v) for v in fields]
    scale = spacing_m / (np.pi * n * power)
    t1 = -scale * np.real(np.conj(ue) * ae + np.conj(un) * an)
    k = np.fft.rfftfreq(n, d=spacing_m) * (2 * np.pi)
    return k, t1


def tail_integral_from_tk(k_rad_per_m: np.ndarray, transfer: np.ndarray) -> np.ndarray:
    """Return `Pi_K(k) = integral_k^kmax T(q)dq`."""
    k = np.asarray(k_rad_per_m, dtype=float).ravel()
    t = np.asarray(transfer, dtype=float).ravel()
    if k.shape != t.shape:
        raise ValueError("k and transfer must have the same shape")
    out = np.full_like(t, np.nan)
    valid = np.isfinite(k) & np.isfinite(t)
    if valid.sum() < 2:
        return out
    index = np.flatnonzero(valid)
    order = index[np.argsort(k[index])]
    ks, ts = k[order], t[order]
    if np.any(np.diff(ks) <= 0):
        raise ValueError("wavenumbers must be strictly increasing")
    segment = 0.5 * (ts[:-1] + ts[1:]) * np.diff(ks)
    out[order] = np.concatenate((np.cumsum(segment[::-1])[::-1], [0.0]))
    return out


def parseval_residual(
    u_east: np.ndarray,
    u_north: np.ndarray,
    a_east: np.ndarray,
    a_north: np.ndarray,
    spacing_m: float,
) -> float:
    """Return `mean(u dot a) + integral(T1 dk)` for the rectangular-window audit."""
    values = [_detrend(np.asarray(v, dtype=float).ravel()) for v in (u_east, u_north, a_east, a_north)]
    k, t1 = transfer_spectrum_T1(*values, spacing_m, detrend=False, taper="none")
    t1[0] *= 0.5
    if values[0].size % 2 == 0:
        t1[-1] *= 0.5
    return float(np.mean(values[0]*values[2] + values[1]*values[3]) + k[1]*t1.sum())


def weighted_flux(k, transfer, ell_km, dy_km):
    """Text S2: reweight a fixed spectrum on an increasing angular grid."""
    from sfs import top_hat_along
    g = top_hat_along(ell_km, dy_km)
    k, t = np.asarray(k), np.asarray(transfer)
    if k.ndim != 1 or k.shape != t.shape or np.any(np.diff(k) <= 0):
        raise ValueError("expected aligned spectra in increasing rad/m")
    response = np.exp(-1j * np.outer(k, np.arange(g.size)*dy_km*1000)) @ g
    return tail_integral_from_tk(k, t * (1 - abs(response)**2))[0]
