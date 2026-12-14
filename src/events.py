"""Signed native flux samples, indexed by zero-based geographic cell IDs."""
import numpy as np


def threshold(pi, mask, p=.90):
    """Call once per filter on the full record; reuse for seasonal subsets."""
    return np.quantile(pi[np.asarray(mask, bool) & np.isfinite(pi)], p)


def accumulate(pi, mask, cell, ncell, cutoff):
    """Add these arrays across granules before computing rates and shares."""
    ok = np.asarray(mask, bool) & np.isfinite(pi) & (cell >= 0) & (cell < ncell)
    x, idx = pi[ok], cell[ok]
    hit, pos = x >= cutoff, x.clip(min=0)
    fields = (None, hit, pos, hit*pos, abs(x), hit*x, x)
    return np.array([np.bincount(idx, weights=f, minlength=ncell) for f in fields])


def budget(stats, latitude, minimum=20):
    """Positive share, signed H90, signed remainder and net / absolute flux."""
    n, h, pos, hp, absolute, hs, total = stats
    w = np.where(n >= minimum, np.cos(np.deg2rad(latitude))/np.maximum(n, 1), 0.)
    def ratio(x, y):
        return (w @ x)/(w @ y) if w @ y > 0 else np.nan
    return dict(share=ratio(hp, pos), event=ratio(hs, absolute),
                other=ratio(total-hs, absolute), net=ratio(total, absolute))


def anomaly(n, h, common):
    """Fixed common support, pooled native background."""
    total = n[common].sum()
    base = h[common].sum()/total if total else np.nan
    return np.where(common & (n > 0), h/np.maximum(n, 1) - base, np.nan)


def spatial(a, b, w, seasonal=False):
    """Common finite cells: weighted correlation and Jaccard of seasonal cores."""
    if not seasonal:
        return w[a & b].sum()/w[a | b].sum() if (a | b).any() else np.nan
    def core(x):
        idx = np.argsort(x)
        cdf = (np.cumsum(w[idx]) - .5*w[idx])/w.sum()
        return x >= np.interp(.75, cdf, x[idx])
    x, y = (v - np.average(v, weights=w) for v in (a, b))
    denom = np.sqrt((w @ (x*x))*(w @ (y*y)))
    return (w @ (x*y)/denom if denom else np.nan), spatial(core(a), core(b), w)
