# Cross-Scale Diagnostics

Array-based calculations for SWOT geostrophic kinetic energy transfer.
This repository contains numerical methods and synthetic tests only.
It excludes research data, data acquisition, regional batch processing and plotting.

## Run
Use Python 3.10+ with NumPy and SciPy. From the repository root:

    python -m pip install -r requirements.txt
    python -B -m pytest -q

For interactive use, add src to PYTHONPATH. Tests illustrate the interfaces.

## Native swaths and scale diagnostics (Sections 2.1-2.3, Texts S1-S2)
- Supply quality-screened arrays with gaps as NaN. Process each wing separately.
  Rows run along track, columns across. Use geographic velocities for EKE.
  swath.rotate returns cross and along velocities (u, v) in m/s.
- Use measured spacing. Gradient and spectrum inputs are in metres.
  SFS lengths and spacing are in km. At 30 km the discrete kernel has 15
  nonzero weights for dy=2.004 km and 16 for exactly 2 km.
- transfer: pair velocities and advection in the same basis on contiguous
  segments (128+ points). For regional spectra, pool samples per wing in
  72 log bins from 0.0005 to 0.25 cycles/km. Average wings equally, convert
  bin centers to rad/m before integration, then average available granule fluxes.
  weighted_flux reweights a fixed spectrum, separately from physical-space SFS.
- shell: exclude columns within 10 km of nadir before patch selection.
  Use make_log_shells(10, 1000, 1.2). Average patches before taking the skew
  part. Rows receive energy from columns. Positive cumulative flux is downscale.
- sfs: intersect geometric masks with finite flux. For filter comparisons
  use common valid samples. Flux is per unit mass (m^2/s^3).

## Event statistics (Figures 3-6, Table S1)
- events: determine quantiles from all valid signed samples per filter.
  Reuse the full-record threshold in each season. Supply integer 0.25-degree
  cell IDs. accumulate returns valid and event counts followed by sums of
  positive, event-positive, absolute, event-signed and total signed flux.
  budget uses latitude in degrees. spatial takes cosine weights on common cells.
- environment: use unfiltered velocities for environmental strain. Use
  product-specific eligible cells for EKE and strain percentiles. For contrast,
  supply visit counts and mean DUACS strain per cell, optionally with one
  stratum ID per track-wing combination or season. Area-average finite results.
- inference: resample 1000 whole cycles for maps, tails and visit contrasts.
  Use common cells (20 samples and 8 cycles per scale) and paired cycle draws
  for 30/100 km enrichment. Retain cells with lower anomaly limit above zero.
  Seasonal maps require 4 cycles and 20 samples per season. For Figure 4a-c
  resample whole granules within each season with bounds=(.05, .95).
  For Figure 6c recompute cell eligibility and percentiles each granule draw.
  repeat_pass uses 2000 multinomial draws for one cell at a time.
