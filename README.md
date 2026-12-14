# Cross-Scale Diagnostics

We used these routines to estimate kinetic energy transfer in the
Kuroshio Extension from SWOT geostrophic velocities. The code covers
spectral and shell-to-shell transfer, subfilter-scale (SFS) flux, and the
occurrence of strong forward-transfer events (H90).

## Along-swath flux

For one swath wing, let `u` and `v` be the cross-track and along-track
velocities in m/s. The first array dimension runs along track. Missing
values are NaN. With `src` on your Python path, the 30 km calculation is:

```python
import numpy as np
from sfs import compute_pi_field_1d_along

pi, mask, _ = compute_pi_field_1d_along(u, v, 30.0, dx_km, dy_km)
valid = mask & np.isfinite(pi)
```

Positive flux indicates transfer toward smaller scales. The SFS routines
take grid spacing in km. The spectral and shell routines use metres.
The discrete filter depends on the measured along-track spacing. For
example, a 30 km filter has 15 nonzero weights at 2.004 km spacing
and 16 at exactly 2 km.

We defined H90 using the 90th percentile of all valid signed fluxes over
the full record at each filter length. We kept that threshold fixed
when comparing seasons.

## Tests

The tests use synthetic arrays and run without satellite data.
From the repository root, with Python 3.10 or later:

```sh
python -m pip install -r requirements.txt
python -m pytest -q
```
