import numpy as np
from environment import contrast, eke, fixed_eke, intensity_ratio, strain, enrichment
from events import accumulate, anomaly, budget, spatial, threshold
from inference import interval, repeat_pass
from sfs import top_hat_along
from swath import advection, patch, rotate, segments
from transfer import weighted_flux


def test_native_budget():
    x = np.array([-3., 1., 2., 4., 5., np.nan, 50.])
    mask = np.arange(7) < 6
    limit = threshold(x, mask, .75)
    assert limit == 4
    stats = accumulate(x, mask, np.array([0, 0, 1, 1, 1, 0, 0]), 2, limit)
    np.testing.assert_array_equal(stats[:2], [[2, 3], [0, 2]])
    b = budget(stats, np.array([0., 60.]), minimum=2)
    np.testing.assert_allclose(b["share"], 9/14)
    np.testing.assert_allclose(b["net"], b["event"] + b["other"])
    np.testing.assert_allclose(anomaly(*stats[:2], np.ones(2, bool)), [-.4, 2/3-.4])


def test_strain_and_patch():
    y, x = np.indices((256, 6), dtype=float)
    u, v = rotate(x, y, y/100, x/100)
    np.testing.assert_allclose(strain(u, -v, 1, 1)[2:-2, 1:-1], 2)
    assert advection(u, v, 1, 1)[0][10, 2] == 2
    valid = x > 0
    valid[30, 1] = False
    assert patch(valid) == (slice(0, 256), slice(2, 6))
    assert segments(valid[:, 1]) == [slice(31, 256)]


def test_visits():
    i = np.arange(11)
    n = np.full(11, 20)
    h = np.where(i < 5, 2, 3)
    assert np.isclose(contrast(n, h, i, i), 5)
    assert np.isnan(contrast(n, h, i, i % 4))
    assert np.isclose(contrast(n, h, i, i % 4, i*0), 5)
    assert np.isclose(enrichment(n, h, i < 5, .1), 1)
    stats = np.array([n, h, h*3, h*np.where(i > 8, 2, 1)])
    assert np.isclose(intensity_ratio(stats, i*0, i*0, i), 2)
    assert eke(i, i) > fixed_eke(i, i, i, n) == 0


def test_sampling():
    x = np.arange(30)
    stats = np.array([x*0+30, 30*(x == 0), x*0+30, 30*(x == 0)])
    assert repeat_pass(stats, seed=1)["significant"]
    assert repeat_pass(stats[:, 1:], seed=1) is None
    lo, hi = interval(lambda draw: x[draw].mean(), 30, seed=4)
    assert lo < x.mean() < hi
    np.testing.assert_allclose(spatial(x, x, x*0+1, seasonal=True), [1, 1])


def test_filter_response():
    assert np.count_nonzero(top_hat_along(30, 2.004)) == 15
    k = np.array([0., np.pi/2000])
    assert np.isclose(weighted_flux(k, np.ones(2), 30, 2.), k[1]/2)
