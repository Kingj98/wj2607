"""One native swath wing. Rows run along track, columns across track."""
import numpy as np
from sfs import _central_diff


def rotate(east, north, lat, lon):
    """Return cross/along components. Unwrap longitudes before use."""
    x = (lon - np.nanmean(lon)) * np.cos(np.deg2rad(np.nanmean(lat)))
    y = lat - np.nanmean(lat)
    dx, dy = np.gradient(x, axis=0), np.gradient(y, axis=0)
    norm = np.hypot(dx, dy)
    norm[[0, -1]] = np.nan
    a, b = dx / norm, dy / norm
    orient = a*np.gradient(y, axis=1) - b*np.gradient(x, axis=1)
    sign = -1 if np.nanmedian(orient[:, 1:-1]) < 0 else 1
    return sign*(a*north - b*east), a*east + b*north


def advection(u, v, dx_m, dy_m):
    """Both horizontal derivatives, in the same basis as u and v."""
    return tuple(u*_central_diff(f, dx_m, 1) + v*_central_diff(f, dy_m, 0)
                 for f in (u, v))


def segments(valid, minimum=128):
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(valid, bool), False]))
    return [slice(a, b) for a, b in edges.reshape(-1, 2) if b-a >= minimum]


def patch(valid, rows=250, cols=3):
    """Mask excluded columns first. Return row and column slices or None."""
    score, best = (0, 0), None
    for i in range(valid.shape[1] - cols + 1):
        for j in range(i + cols, valid.shape[1] + 1):
            for run in segments(valid[:, i:j].all(axis=1), rows):
                size = (run.stop-run.start, j-i)
                if size > score:
                    score, best = size, (run, slice(i, j))
    return best
