"""Checks on the maths behind the LightGBM range forecasts."""
import numpy as np
from scipy.stats import nbinom

from modelling.config import QUANTILES
from modelling.lgbm_models import ANCHOR_QUANTILES, fit_dispersion, interpolate_quantiles, nb_quantiles


def test_interpolation_hits_anchors_exactly_and_stays_sorted():
    anchors = np.array([[1, 2, 4, 6, 9, 12, 15, 20]], dtype=float)
    out = interpolate_quantiles(anchors, ANCHOR_QUANTILES, QUANTILES)
    for i, q in enumerate(QUANTILES):
        if q in ANCHOR_QUANTILES:
            assert out[0, i] == anchors[0, ANCHOR_QUANTILES.index(q)]
    assert np.all(np.diff(out[0]) >= 0)


def test_negative_binomial_has_requested_mean_and_variance():
    mu, alpha = 10.0, 0.3
    n, p = 1 / alpha, (1 / alpha) / (1 / alpha + mu)
    assert np.isclose(nbinom.mean(n, p), mu)
    assert np.isclose(nbinom.var(n, p), mu + alpha * mu**2)
    q = nb_quantiles(np.array([mu]), alpha, QUANTILES)
    assert np.all(np.diff(q[0]) >= 0)


def test_dispersion_recovers_true_alpha_from_simulated_demand():
    rng = np.random.default_rng(1)
    mu = rng.gamma(2, 5, size=200_000)
    true_alpha = 0.4
    n = 1 / true_alpha
    y = rng.negative_binomial(n, n / (n + mu))
    assert abs(fit_dispersion(y, mu) - true_alpha) < 0.02
