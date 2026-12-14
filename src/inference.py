"""Block resampling and the repeat-pass null model (Text S1)."""
import numpy as np


def interval(statistic, blocks, seed, draws=1000, bounds=(.025, .975)):
    """statistic(indices) must retain duplicates and use the same draw across filters."""
    rng = np.random.default_rng(seed)
    samples = [statistic(rng.integers(blocks, size=blocks)) for _ in range(draws)]
    return np.nanquantile(samples, bounds, axis=0)


def repeat_pass(stats, seed, draws=2000):
    """One cell, one column per pass. Return None for ineligible cells."""
    n, h, pos, hp = stats[:4, stats[0] > 0]
    if len(n) < 30 or h.sum() < 20 or hp.sum() <= 0:
        return None
    observed = hp.max()/hp.sum()
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(int(h.sum()), n/n.sum(), size=draws)
    flux = counts*(pos/n)
    total = flux.sum(axis=1)
    good = np.isfinite(total) & (total > 0)
    if not good.any():
        return None
    null = flux[good].max(axis=1)/total[good]
    p = (1 + (null >= observed).sum())/(1 + len(null))
    median, q95 = np.quantile(null, [.5, .95])
    return dict(observed=observed, median=median, q95=q95, p=p,
                significant=bool(observed > q95 and p < .05))
