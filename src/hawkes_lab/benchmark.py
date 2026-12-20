"""End-to-end benchmark across 4 stochastic point-process regimes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import check_grad

from .hawkes import (
    DiurnalPoissonModel,
    EventSequence,
    ExpHawkesModel,
    HomogeneousPoissonModel,
    MultiScaleHawkesModel,
    cascade_4d_params,
    exp_hawkes_ll_and_grad,
    exp_hawkes_ll_naive,
    ks_test_expon,
    make_regime,
    stationary_mean_rates,
)
from .neural import NeuralHawkesModel

REGIMES = ("cascade_4d", "power_law", "inhibitory_2d", "diurnal_poisson")


def _inter_event_cv(seq: EventSequence) -> float:
    """Mean per-dimension inter-event coefficient of variation (<1 inhibitory, 1 Poisson, >1 bursty)."""
    cvs = []
    for d in range(seq.n_dims):
        ts = seq.times[seq.types == d]
        if len(ts) > 5:
            dt = np.diff(ts)
            cvs.append(float(np.std(dt) / max(np.mean(dt), 1e-12)))
    return float(np.mean(cvs)) if cvs else 1.0


def _graph_metrics(g_true: np.ndarray, g_hat: np.ndarray, thresh: float = 0.08) -> dict[str, float]:
    mae = float(np.mean(np.abs(g_true - g_hat)))
    pred = g_hat >= thresh
    truth = g_true >= thresh
    tp = float(np.sum(pred & truth))
    fp = float(np.sum(pred & ~truth))
    fn = float(np.sum(~pred & truth))
    prec = tp / max(tp + fp, 1.0)
    rec = tp / max(tp + fn, 1.0)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12) if (tp > 0) else 0.0
    rho_true = float(np.max(np.abs(np.linalg.eigvals(g_true))))
    rho_hat = float(np.max(np.abs(np.linalg.eigvals(g_hat))))
    return {
        "mae": mae,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "false_positives": fp,
        "rho_true": rho_true,
        "rho_hat": rho_hat,
        "rho_abs_err": abs(rho_hat - rho_true),
    }


def verify_math(seed: int = 0) -> dict[str, float]:
    """Numerically verify O(N) recursion vs O(N^2) naive LL, analytical grad, and stationary rate."""
    mu, alpha, beta = cascade_4d_params()
    seq, _ = make_regime("cascade_4d", t_end=35.0, seed=seed)
    ll_rec, _, _, _ = exp_hawkes_ll_and_grad(seq, mu, alpha, beta)
    ll_naive = exp_hawkes_ll_naive(seq, mu, alpha, beta)
    ll_diff = abs(ll_rec - ll_naive)

    m = seq.n_dims
    x0 = np.concatenate([mu, alpha.ravel(), np.log(beta[0])])

    def fn(x: np.ndarray) -> float:
        m_v = x[:m]
        a_v = x[m : m + m * m].reshape(m, m)
        b_v = np.broadcast_to(np.exp(x[m + m * m :])[None, :], (m, m))
        val, _, _, _ = exp_hawkes_ll_and_grad(seq, m_v, a_v, b_v)
        return -val

    def grad(x: np.ndarray) -> np.ndarray:
        m_v = x[:m]
        a_v = x[m : m + m * m].reshape(m, m)
        b_src = np.exp(x[m + m * m :])
        b_v = np.broadcast_to(b_src[None, :], (m, m))
        _, g_mu, g_a, g_b = exp_hawkes_ll_and_grad(seq, m_v, a_v, b_v)
        return np.concatenate([-g_mu, -g_a.ravel(), -(np.sum(g_b, axis=0) * b_src)])

    grad_err = float(check_grad(fn, grad, x0))
    grad_norm = float(np.linalg.norm(grad(x0)))
    rel_grad_err = grad_err / max(grad_norm, 1.0)

    long_seq, _ = make_regime("cascade_4d", t_end=2500.0, seed=seed + 1)
    emp_rates = np.bincount(long_seq.types, minlength=m).astype(np.float64) / long_seq.t_end
    theo_rates = stationary_mean_rates(mu, alpha, beta)
    max_rate_rel_err = float(np.max(np.abs(emp_rates - theo_rates) / theo_rates))
    return {
        "ll_abs_diff": float(ll_diff),
        "rel_grad_err": float(rel_grad_err),
        "max_stationary_rate_rel_err": max_rate_rel_err,
    }


def run_benchmark(out_json: Path | None = None, seed: int = 42) -> dict[str, Any]:
    print("[hawkes-lab] 1/5 verifying exact O(N) likelihood, analytical grad, and Ogata rates...")
    math_check = verify_math(seed=seed)
    print(
        f"  |LL_rec - LL_naive| = {math_check['ll_abs_diff']:.2e} | "
        f"rel_grad_err = {math_check['rel_grad_err']:.2e} | "
        f"stationary rate max rel err = {math_check['max_stationary_rate_rel_err']:.2%}"
    )

    results: dict[str, Any] = {"math_verification": math_check, "regimes": {}}

    for idx, regime in enumerate(REGIMES):
        print(f"[hawkes-lab] {idx + 2}/5 regime={regime} ...")
        seq, meta = make_regime(regime, seed=seed + idx * 101)
        t_split = 0.7 * seq.t_end
        train_seq = seq.slice_window(0.0, t_split)
        test_seq = seq.slice_window(t_split, seq.t_end)
        cv = _inter_event_cv(seq)

        print(f"  events: train={len(train_seq)}, test={len(test_seq)}, mean_IEI_CV={cv:.3f}")

        # Note: DiurnalPoisson uses FFT period detection directly on train_seq (no oracle!)
        est_period = DiurnalPoissonModel.estimate_period(train_seq)
        models: dict[str, Any] = {
            "hom_poisson": HomogeneousPoissonModel.fit(train_seq),
            "diurnal_poisson": DiurnalPoissonModel.fit(train_seq, period=est_period, n_harmonics=2, l2_reg=0.5),
            "exp_hawkes": ExpHawkesModel.fit(train_seq, l1_branch=0.02, n_restarts=2, seed=seed + idx),
            "multiscale_hawkes": MultiScaleHawkesModel.fit(train_seq, betas=(0.12, 0.5, 2.0, 8.0), l1_branch=0.02),
            "neural_hawkes": NeuralHawkesModel.fit(
                train_seq,
                hidden_dim=32,
                win_len=64,
                stride=24,
                epochs=90,
                lr=4e-3,
                n_quad=8,
                seed=seed + idx,
            ),
        }

        regime_entry: dict[str, Any] = {
            "n_dims": seq.n_dims,
            "t_end": float(seq.t_end),
            "n_train": len(train_seq),
            "n_test": len(test_seq),
            "inter_event_cv": cv,
            "fft_estimated_period": float(est_period),
            "models": {},
        }

        if "branching" in meta:
            regime_entry["branching_true"] = np.asarray(meta["branching"]).tolist()
            regime_entry["spectral_radius_true"] = float(meta["spectral_radius"])

        for m_name, model in models.items():
            ll_test = float(model.log_likelihood(test_seq))
            nll_per_event = -ll_test / max(len(test_seq), 1)
            taus, _ = model.residuals(test_seq)
            ks_stat, ks_p = ks_test_expon(taus)
            m_info: dict[str, Any] = {
                "test_nll_per_event": nll_per_event,
                "test_ll": ll_test,
                "ks_stat": ks_stat,
                "ks_pvalue": ks_p,
            }
            if hasattr(model, "branching_matrix"):
                g_hat = np.asarray(model.branching_matrix)
                m_info["branching_hat"] = g_hat.tolist()
                m_info["spectral_radius_hat"] = float(model.spectral_radius)
                if "branching" in meta:
                    m_info["graph_recovery"] = _graph_metrics(np.asarray(meta["branching"]), g_hat)
            regime_entry["models"][m_name] = m_info
            extra = ""
            if "graph_recovery" in m_info:
                gr = m_info["graph_recovery"]
                extra = f" | G_MAE={gr['mae']:.3f} F1={gr['f1']:.3f} rho={gr['rho_hat']:.3f}"
            elif "spectral_radius_hat" in m_info:
                extra = f" | rho={m_info['spectral_radius_hat']:.3f}"
            print(
                f"    {m_name:18s}: test_NLL/evt={nll_per_event:+.4f} | "
                f"KS={ks_stat:.3f} (p={ks_p:.2e}){extra}"
            )

        # Save small QQ quantiles (50 points) so viz.py reproduces exact plots from JSON
        qq_probs = np.linspace(0.01, 0.99, 60)
        qq_theo = -np.log(1.0 - qq_probs)
        regime_entry["qq_theo"] = qq_theo.tolist()
        for m_name, model in models.items():
            taus, _ = model.residuals(test_seq)
            if len(taus) >= 5:
                emp = np.quantile(taus, qq_probs)
                regime_entry["models"][m_name]["qq_emp"] = emp.tolist()
            else:
                regime_entry["models"][m_name]["qq_emp"] = qq_theo.tolist()

        results["regimes"][regime] = regime_entry

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2))
        print(f"[hawkes-lab] saved report to {out_json}")
    return results
