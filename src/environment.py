"""Strain, geographic EKE and occurrence versus mean positive flux per event."""
import numpy as np
from sfs import _strain


def strain(u, v, dx_m, dy_m):
    xx, yy, xy = _strain(u, v, dx_m, dy_m)
    return np.hypot(xx - yy, 2*xy)


def eke(east, north, weights=None):
    """One cell, or one fixed node. Supply paired finite geographic components."""
    def variance(x):
        return np.average((x - np.average(x, weights=weights))**2, weights=weights)
    return .5*(variance(east) + variance(north))


def fixed_eke(east, north, node, weights):
    groups = [node == i for i in np.unique(node)]
    values = [eke(east[g], north[g], weights[g]) for g in groups]
    return np.average(values, weights=[weights[g].sum() for g in groups])


def enrichment(n, h, group, reference=None):
    """Pool counts, using either a supplied tail rate or the eligible background."""
    base = h.sum()/n.sum() if reference is None else reference
    return h[group].sum()/n[group].sum()/base if n[group].sum() and base else np.nan


def intensity_ratio(stats, latitude, energy, deformation):
    n, h, _, hp = stats[:4]
    ok = (n >= 20) & np.isfinite(energy) & np.isfinite(deformation)
    if not ok.any():
        return np.nan
    upper = ok & (energy >= np.quantile(energy[ok], .75))
    low, high = np.quantile(deformation[ok], [.5, .9])
    def intensity(g):
        w = np.cos(np.deg2rad(latitude[g]))/n[g]
        return (w @ hp[g])/(w @ h[g]) if w @ h[g] else np.nan
    return intensity(upper & (deformation >= high))/intensity(upper & (deformation <= low))


def contrast(n, h, deformation, cycle, strata=None):
    """One cell, one row per visit. Return higher minus lower in percentage points."""
    minimum = 5 if strata is None else 4
    groups = np.zeros(len(n)) if strata is None else strata
    differences = []
    for key in np.unique(groups):
        valid = (groups == key) & np.isfinite(deformation) & (n > 0)
        if not valid.any():
            continue
        median = np.median(deformation[valid])
        lo, hi = valid & (deformation < median), valid & (deformation > median)
        if all(n[g].sum() >= 20 and np.unique(cycle[g]).size >= minimum for g in (lo, hi)):
            differences.append(h[hi].sum()/n[hi].sum() - h[lo].sum()/n[lo].sum())
    return 100*np.mean(differences) if differences else np.nan
