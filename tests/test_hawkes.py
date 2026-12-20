"""Unit tests verifying exact O(N) Hawkes math, analytical gradients, thinning rates,
time-rescaling theorem uniformity, and NeuralHawkes forward/loss sanity.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import check_grad

from hawkes_lab.hawkes import (
    ExpHawkesModel,
    cascade_4d_params,
    exp_hawkes_compensator_residuals,
    exp_hawkes_ll_and_grad,
    exp_hawkes_ll_naive,
    ks_test_expon,
    make_regime,
    stationary_mean_rates,
)
from hawkes_lab.neural import NeuralHawkesModel


def test_recursive_ll_matches_naive_exact() -> None:
    mu, alpha, beta = cascade_4d_params()
    seq, _ = make_regime("cascade_4d", t_end=30.0, seed=3)
    ll_rec, _, _, _ = exp_hawkes_ll_and_grad(seq, mu, alpha, beta)
    ll_naive = exp_hawkes_ll_naive(seq, mu, alpha, beta)
    assert abs(ll_rec - ll_naive) < 1e-9


def test_analytical_gradient_matches_finite_diff() -> None:
    mu, alpha, beta = cascade_4d_params()
    seq, _ = make_regime("cascade_4d", t_end=25.0, seed=5)
    m = seq.n_dims
    x0 = np.concatenate([mu, alpha.ravel(), np.log(beta[0])])

    def fn(x: np.ndarray) -> float:
        mv = x[:m]
        av = x[m : m + m * m].reshape(m, m)
        bv = np.broadcast_to(np.exp(x[m + m * m :])[None, :], (m, m))
        val, _, _, _ = exp_hawkes_ll_and_grad(seq, mv, av, bv, l1_branch=0.05)
        return -val

    def grad(x: np.ndarray) -> np.ndarray:
        mv = x[:m]
        av = x[m : m + m * m].reshape(m, m)
        bs = np.exp(x[m + m * m :])
        bv = np.broadcast_to(bs[None, :], (m, m))
        _, g_mu, g_a, g_b = exp_hawkes_ll_and_grad(seq, mv, av, bv, l1_branch=0.05)
        return np.concatenate([-g_mu, -g_a.ravel(), -(np.sum(g_b, axis=0) * bs)])

    err = check_grad(fn, grad, x0)
    assert err / max(np.linalg.norm(grad(x0)), 1.0) < 1e-5


def test_ogata_rates_and_time_rescaling_ks() -> None:
    mu, alpha, beta = cascade_4d_params()
    seq, _ = make_regime("cascade_4d", t_end=1500.0, seed=11)
    emp_rate = np.bincount(seq.types, minlength=4).astype(np.float64) / seq.t_end
    theo_rate = stationary_mean_rates(mu, alpha, beta)
    assert np.max(np.abs(emp_rate - theo_rate) / theo_rate) < 0.08

    taus, _ = exp_hawkes_compensator_residuals(seq, mu, alpha, beta)
    ks_stat, ks_p = ks_test_expon(taus)
    assert ks_stat < 0.04
    assert ks_p > 0.05


def test_exp_hawkes_mle_and_neural_smoke() -> None:
    seq, meta = make_regime("cascade_4d", t_end=450.0, seed=9)
    fit = ExpHawkesModel.fit(seq, l1_branch=0.02, n_restarts=1, seed=9)
    mae = float(np.mean(np.abs(fit.branching_matrix - meta["branching"])))
    assert mae < 0.09

    # NeuralHawkes trains cleanly and produces finite LL and residuals
    inh_seq, _ = make_regime("inhibitory_2d", t_end=80.0, seed=2)
    train = inh_seq.slice_window(0.0, 56.0)
    test = inh_seq.slice_window(56.0, 80.0)
    nh = NeuralHawkesModel.fit(train, hidden_dim=16, win_len=24, stride=12, epochs=6, lr=5e-3, n_quad=4, seed=2)
    ll = nh.log_likelihood(test, n_quad=4)
    taus, _ = nh.residuals(test, n_quad=4)
    assert np.isfinite(ll)
    assert len(taus) == len(test)
    assert np.all(taus >= 0.0)
