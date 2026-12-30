"""Tests for the Bass diffusion curve and its calibration."""

import math

import numpy as np
import pytest

from absorption import bass_cdf, bass_cumulative, bass_peak_time, fit_bass


def test_cdf_matches_closed_form_by_hand():
    p, q, t = 0.03, 0.38, 5.0
    e = math.exp(-(p + q) * t)
    expected = (1 - e) / (1 + (q / p) * e)
    assert bass_cdf(t, p, q) == pytest.approx(expected, rel=1e-12)
    # Independent spot value worked out by hand: e = exp(-2.05) = 0.128735...
    assert float(bass_cdf(t, p, q)) == pytest.approx(0.331201, abs=1e-5)


def test_cdf_limits_and_monotonicity():
    t = np.linspace(0, 60, 601)
    f = bass_cdf(t, 0.02, 0.4)
    assert f[0] == 0.0
    assert f[-1] == pytest.approx(1.0, abs=1e-9)
    assert np.all(np.diff(f) > 0)
    assert np.all((f >= 0) & (f < 1))
    assert bass_cdf(-3.0, 0.02, 0.4) == 0.0


def test_cdf_reduces_to_exponential_when_no_imitation():
    t = np.array([0.5, 1.0, 4.0, 10.0])
    p = 0.15
    np.testing.assert_allclose(bass_cdf(t, p, 0.0), 1 - np.exp(-p * t), rtol=1e-12)


def test_peak_time_matches_numerical_maximum_of_rate():
    p, q = 0.02, 0.45
    t = np.linspace(0, 30, 300001)
    rate = np.gradient(bass_cdf(t, p, q), t)
    assert t[int(np.argmax(rate))] == pytest.approx(bass_peak_time(p, q), abs=1e-3)
    assert bass_peak_time(p, q) == pytest.approx(math.log(q / p) / (p + q))
    assert bass_peak_time(0.3, 0.1) == 0.0


def test_fit_recovers_planted_parameters():
    p, q, m = 0.03, 0.40, 150.0
    t = np.arange(1, 16, dtype=float)
    fit = fit_bass(t, bass_cumulative(t, p, q, m))
    assert fit.p == pytest.approx(p, rel=1e-3)
    assert fit.q == pytest.approx(q, rel=1e-3)
    assert fit.m == pytest.approx(m, rel=1e-3)
    assert fit.sse < 1e-6
    assert fit.r_squared == pytest.approx(1.0, abs=1e-9)


def test_fit_is_robust_to_moderate_noise():
    p, q, m = 0.02, 0.50, 80.0
    t = np.arange(1, 19, dtype=float)
    rng = np.random.default_rng(123)
    y = bass_cumulative(t, p, q, m) + rng.normal(0, 0.8, t.size)
    fit = fit_bass(t, np.clip(y, 0, None))
    assert fit.m == pytest.approx(m, rel=0.05)
    assert fit.q == pytest.approx(q, rel=0.15)
    assert fit.r_squared > 0.99


def test_fit_rejects_bad_input():
    with pytest.raises(ValueError, match="at least 4"):
        fit_bass([1, 2, 3], [1, 2, 3])
    with pytest.raises(ValueError, match="same length"):
        fit_bass([1, 2, 3, 4], [1, 2, 3])
    with pytest.raises(ValueError, match="non-negative"):
        fit_bass([1, 2, 3, 4], [1, -2, 3, 4])
    with pytest.raises(ValueError, match="p must be > 0"):
        bass_cdf(1.0, 0.0, 0.3)
