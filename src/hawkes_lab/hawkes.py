"""Core multivariate point-process math: exact O(N) Hawkes likelihood, analytical
gradients, Ogata modified thinning simulator, multi-scale exponential bank,
harmonic non-homogeneous Poisson baseline, and time-rescaling KS diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import kstest


@dataclass(frozen=True)
class EventSequence:
    """Strictly time-ordered marked point process sequence on [0, t_end]."""

    times: np.ndarray  # shape (N,), float64, sorted in [0, t_end]
    types: np.ndarray  # shape (N,), int64, values in [0, n_dims)
    t_end: float
    n_dims: int

    def __post_init__(self) -> None:
        if len(self.times) != len(self.types):
            raise ValueError("times and types must have equal length")
        if len(self.times) > 1 and np.any(np.diff(self.times) < 0):
            raise ValueError("times must be non-decreasing")

    def __len__(self) -> int:
        return int(len(self.times))

    def slice_window(self, t_start: float, t_end: float) -> EventSequence:
        """Return events in [t_start, t_end), shifted so t_start becomes 0."""
        mask = (self.times >= t_start) & (self.times < t_end)
        return EventSequence(
            times=self.times[mask] - t_start,
            types=self.types[mask].copy(),
            t_end=float(t_end - t_start),
            n_dims=self.n_dims,
        )


def branching_spectral_radius(alpha: np.ndarray, beta: np.ndarray) -> float:
    """Spectral radius rho(G) of the branching matrix G_ij = alpha_ij / beta_ij."""
    g = alpha / np.maximum(beta, 1e-12)
    eigvals = np.linalg.eigvals(g)
    return float(np.max(np.abs(eigvals)))


def stationary_mean_rates(mu: np.ndarray, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Exact stationary mean intensity E[lambda] = (I - G)^(-1) mu for rho(G) < 1."""
    g = alpha / np.maximum(beta, 1e-12)
    mat = np.eye(len(mu)) - g
    return np.linalg.solve(mat, mu)


def _softplus(x: np.ndarray, scale: float = 0.25) -> np.ndarray:
    """Scaled softplus: scale * log(1 + exp(x / scale)), numerically stable."""
    z = x / scale
    return scale * (np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z))))


# ---------------------------------------------------------------------------
# Exact O(N) Multivariate Exponential Hawkes likelihood + analytical gradient
# ---------------------------------------------------------------------------


def exp_hawkes_ll_and_grad(
    seq: EventSequence,
    mu: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    l1_branch: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(N * M^2) log-likelihood and gradients for multivariate exponential Hawkes.

    lambda_i(t) = mu_i + sum_j sum_{t_k^j < t} alpha_ij * exp(-beta_ij * (t - t_k^j))

    Optional L1 penalty subtracts l1_branch * sum_{i,j} (alpha_ij / beta_ij).
    Under alpha_ij >= 0, this penalty is exact and smooth.
    """
    m = seq.n_dims
    mu = np.asarray(mu, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    if np.any(mu <= 0) or np.any(alpha < 0) or np.any(beta <= 0):
        return -1e30, np.zeros_like(mu), np.zeros_like(alpha), np.zeros_like(beta)

    times = seq.times
    types = seq.types
    n = len(times)
    t_end = float(seq.t_end)

    r_state = np.zeros((m, m), dtype=np.float64)
    d_state = np.zeros((m, m), dtype=np.float64)  # dR_ij / dbeta_ij

    grad_mu = np.full(m, -t_end, dtype=np.float64)
    grad_alpha = np.zeros((m, m), dtype=np.float64)
    grad_beta = np.zeros((m, m), dtype=np.float64)
    ll = -float(np.sum(mu) * t_end)

    if n > 0:
        prev_t = 0.0
        prev_c = -1
        for k in range(n):
            t_k = float(times[k])
            c_k = int(types[k])
            if k > 0:
                dt = t_k - prev_t
                u = r_state.copy()
                u[:, prev_c] += 1.0
                decay = np.exp(-beta * dt)
                r_state = decay * u
                d_state = decay * (d_state - dt * u)
            prev_t = t_k
            prev_c = c_k

            lam_c = float(mu[c_k] + np.dot(alpha[c_k], r_state[c_k]))
            if lam_c <= 1e-18:
                return -1e30, np.zeros_like(mu), np.zeros_like(alpha), np.zeros_like(beta)
            inv_lam = 1.0 / lam_c
            ll += float(np.log(lam_c))
            grad_mu[c_k] += inv_lam
            grad_alpha[c_k] += r_state[c_k] * inv_lam
            grad_beta[c_k] += alpha[c_k] * d_state[c_k] * inv_lam

        # Exact compensator integral sum over all events and target dimensions
        rem = t_end - times  # shape (N,)
        for j in range(m):
            mask_j = types == j
            if not np.any(mask_j):
                continue
            rem_j = rem[mask_j]  # shape (N_j,)
            for i in range(m):
                b = float(beta[i, j])
                a = float(alpha[i, j])
                e = np.exp(-b * rem_j)
                one_minus_e = 1.0 - e
                integral_ij = float(np.sum(one_minus_e)) / b
                ll -= a * integral_ij
                grad_alpha[i, j] -= integral_ij
                if a != 0.0:
                    d_int_db = float(np.sum(b * rem_j * e - one_minus_e)) / (b * b)
                    grad_beta[i, j] -= a * d_int_db

    if l1_branch > 0.0:
        ll -= l1_branch * float(np.sum(alpha / beta))
        grad_alpha -= l1_branch / beta
        grad_beta += l1_branch * alpha / (beta * beta)

    return ll, grad_mu, grad_alpha, grad_beta


def exp_hawkes_ll_naive(
    seq: EventSequence,
    mu: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> float:
    """Reference O(N^2) log-likelihood for unit-testing the O(N) recursion."""
    times = seq.times
    types = seq.types
    t_end = float(seq.t_end)
    ll = -float(np.sum(mu) * t_end)
    for k in range(len(times)):
        t_k = times[k]
        c_k = int(types[k])
        lam = float(mu[c_k])
        if k > 0:
            dt = t_k - times[:k]
            cj = types[:k]
            lam += float(np.sum(alpha[c_k, cj] * np.exp(-beta[c_k, cj] * dt)))
        ll += float(np.log(max(lam, 1e-18)))
    for k in range(len(times)):
        rem = t_end - times[k]
        cj = int(types[k])
        ll -= float(np.sum((alpha[:, cj] / beta[:, cj]) * (1.0 - np.exp(-beta[:, cj] * rem))))
    return ll


def exp_hawkes_compensator_residuals(
    seq: EventSequence,
    mu: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Exact time-rescaled inter-event times tau_{i,m} = Lambda_i(t_{i,m}) - Lambda_i(t_{i,m-1}).

    Returns (pooled_taus, per_dim_taus).
    """
    m = seq.n_dims
    times = seq.times
    types = seq.types
    n = len(times)
    if n == 0:
        return np.empty(0), [np.empty(0) for _ in range(m)]

    r_state = np.zeros((m, m), dtype=np.float64)
    acc = np.zeros(m, dtype=np.float64)
    per_dim: list[list[float]] = [[] for _ in range(m)]
    pooled: list[float] = []
    g = alpha / beta

    prev_t = 0.0
    prev_c = -1
    for k in range(n):
        t_k = float(times[k])
        c_k = int(types[k])
        dt = t_k - prev_t
        if dt > 0.0:
            u = r_state.copy()
            if prev_c >= 0:
                u[:, prev_c] += 1.0
            decay = np.exp(-beta * dt)
            acc += mu * dt + np.sum(g * u * (1.0 - decay), axis=1)
            r_state = decay * u
        elif prev_c >= 0:
            r_state[:, prev_c] += 1.0

        tau = float(acc[c_k])
        per_dim[c_k].append(tau)
        pooled.append(tau)
        acc[c_k] = 0.0
        prev_t = t_k
        prev_c = c_k

    return np.asarray(pooled, dtype=np.float64), [np.asarray(v, dtype=np.float64) for v in per_dim]


def exp_hawkes_intensity_grid(
    seq: EventSequence,
    grid: np.ndarray,
    mu: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> np.ndarray:
    """Evaluate exact lambda(t) of shape (len(grid), n_dims) at sorted query times."""
    m = seq.n_dims
    out = np.empty((len(grid), m), dtype=np.float64)
    r_state = np.zeros((m, m), dtype=np.float64)
    times = seq.times
    types = seq.types
    n = len(times)
    idx = 0
    prev_t = 0.0

    for gi, t_q in enumerate(grid):
        t_q_f = float(t_q)
        while idx < n and times[idx] < t_q_f:
            dt = float(times[idx]) - prev_t
            if dt > 0.0:
                r_state *= np.exp(-beta * dt)
            r_state[:, int(types[idx])] += 1.0
            prev_t = float(times[idx])
            idx += 1
        dt = t_q_f - prev_t
        if dt > 0.0:
            r_state *= np.exp(-beta * dt)
            prev_t = t_q_f
        out[gi] = mu + np.sum(alpha * r_state, axis=1)
    return out


# ---------------------------------------------------------------------------
# Fitted parametric point-process models
# ---------------------------------------------------------------------------


def ks_test_expon(taus: np.ndarray) -> tuple[float, float]:
    """Kolmogorov-Smirnov test comparing time-rescaled inter-event times to Exp(1)."""
    if len(taus) < 5:
        return 1.0, 0.0
    stat = kstest(taus, "expon")
    return float(stat.statistic), float(stat.pvalue)


@dataclass
class HomogeneousPoissonModel:
    mu: np.ndarray

    @classmethod
    def fit(cls, seq: EventSequence) -> HomogeneousPoissonModel:
        counts = np.bincount(seq.types, minlength=seq.n_dims).astype(np.float64)
        mu = np.maximum(counts / max(seq.t_end, 1e-12), 1e-6)
        return cls(mu=mu)

    def log_likelihood(self, seq: EventSequence) -> float:
        counts = np.bincount(seq.types, minlength=seq.n_dims).astype(np.float64)
        return float(np.sum(counts * np.log(self.mu) - self.mu * seq.t_end))

    def residuals(self, seq: EventSequence) -> tuple[np.ndarray, list[np.ndarray]]:
        m = seq.n_dims
        last_t = np.zeros(m, dtype=np.float64)
        per_dim: list[list[float]] = [[] for _ in range(m)]
        pooled: list[float] = []
        for t_k, c_k in zip(seq.times, seq.types, strict=True):
            c = int(c_k)
            tau = float(self.mu[c] * (t_k - last_t[c]))
            per_dim[c].append(tau)
            pooled.append(tau)
            last_t[c] = float(t_k)
        return np.asarray(pooled), [np.asarray(v) for v in per_dim]

    def intensity_grid(self, seq: EventSequence, grid: np.ndarray) -> np.ndarray:
        return np.tile(self.mu[None, :], (len(grid), 1))


@dataclass
class DiurnalPoissonModel:
    """Non-homogeneous Poisson with harmonic seasonality: log lambda_i(t) = a_i + B(t) w_i."""

    period: float
    n_harmonics: int
    intercept: np.ndarray  # (M,)
    weights: np.ndarray  # (M, 2 * n_harmonics)

    def _basis(self, t: np.ndarray) -> np.ndarray:
        cols = []
        omega = 2.0 * np.pi / self.period
        for h in range(1, self.n_harmonics + 1):
            cols.append(np.cos(h * omega * t))
            cols.append(np.sin(h * omega * t))
        return np.column_stack(cols) if cols else np.empty((len(t), 0))

    @staticmethod
    def estimate_period(seq: EventSequence, min_period: float = 4.0, max_period: float | None = None) -> float:
        """Estimate dominant seasonal period from binned aggregate counts via FFT."""
        t_end = float(seq.t_end)
        if max_period is None:
            max_period = t_end / 3.0
        n_bins = min(max(64, int(t_end * 4)), 4096)
        hist, _ = np.histogram(seq.times, bins=n_bins, range=(0.0, t_end))
        sig = hist.astype(np.float64) - np.mean(hist)
        spec = np.abs(np.fft.rfft(sig))
        freqs = np.fft.rfftfreq(n_bins, d=t_end / n_bins)
        valid = (freqs > 1.0 / max_period) & (freqs < 1.0 / min_period)
        if not np.any(valid):
            return 20.0
        sub_spec = spec[valid]
        sub_freqs = freqs[valid]
        best = int(np.argmax(sub_spec))
        return float(1.0 / sub_freqs[best])

    @classmethod
    def fit(
        cls,
        seq: EventSequence,
        period: float | None = None,
        n_harmonics: int = 2,
        l2_reg: float = 0.25,
    ) -> DiurnalPoissonModel:
        if period is None:
            period = cls.estimate_period(seq)
        m = seq.n_dims
        t_end = float(seq.t_end)
        n_quad = max(256, int(round(t_end / period * 64)))
        quad_t = np.linspace(0.0, t_end, n_quad)
        dt_w = np.full(n_quad, t_end / (n_quad - 1))
        dt_w[0] *= 0.5
        dt_w[-1] *= 0.5
        tmp = cls(period=period, n_harmonics=n_harmonics, intercept=np.zeros(m), weights=np.zeros((m, 2 * n_harmonics)))
        b_quad = tmp._basis(quad_t)
        b_evt = tmp._basis(seq.times)

        intercept = np.zeros(m, dtype=np.float64)
        weights = np.zeros((m, 2 * n_harmonics), dtype=np.float64)

        for i in range(m):
            mask = seq.types == i
            b_i = b_evt[mask]
            n_i = float(np.sum(mask))
            x0 = np.zeros(1 + 2 * n_harmonics, dtype=np.float64)
            x0[0] = np.log(max(n_i / max(t_end, 1e-6), 1e-5))

            def nll_and_grad(x: np.ndarray, b_i: np.ndarray = b_i, n_i: float = n_i) -> tuple[float, np.ndarray]:
                a = x[0]
                w = x[1:]
                eta_q = np.clip(a + b_quad @ w, -20.0, 20.0)
                lam_q = np.exp(eta_q)
                w_lam = dt_w * lam_q
                integral = float(np.sum(w_lam))
                nll = integral - n_i * a - float(np.sum(b_i @ w)) + 0.5 * l2_reg * float(np.dot(w, w))
                g_a = integral - n_i
                g_w = b_quad.T @ w_lam - np.sum(b_i, axis=0) + l2_reg * w
                return float(nll), np.concatenate([[g_a], g_w])

            res = minimize(nll_and_grad, x0, jac=True, method="L-BFGS-B")
            intercept[i] = float(res.x[0])
            weights[i] = res.x[1:]
        return cls(period=period, n_harmonics=n_harmonics, intercept=intercept, weights=weights)

    def intensity_grid(self, seq: EventSequence, grid: np.ndarray) -> np.ndarray:
        del seq
        b = self._basis(grid)
        eta = np.clip(self.intercept[None, :] + b @ self.weights.T, -20.0, 20.0)
        return np.exp(eta)

    def log_likelihood(self, seq: EventSequence) -> float:
        t_end = float(seq.t_end)
        n_quad = max(256, int(round(t_end / self.period * 64)))
        quad_t = np.linspace(0.0, t_end, n_quad)
        lam_q = self.intensity_grid(seq, quad_t)
        integral = float(np.sum(np.trapezoid(lam_q, quad_t, axis=0)))
        lam_e = self.intensity_grid(seq, seq.times)
        ll_evt = float(np.sum(np.log(np.maximum(lam_e[np.arange(len(seq)), seq.types], 1e-18))))
        return ll_evt - integral

    def residuals(self, seq: EventSequence) -> tuple[np.ndarray, list[np.ndarray]]:
        """High-resolution cumulative-trapezoid compensator residuals."""
        m = seq.n_dims
        t_end = float(seq.t_end)
        n_grid = max(2048, int(round(t_end / self.period * 128)))
        grid = np.linspace(0.0, t_end, n_grid)
        lam_g = self.intensity_grid(seq, grid)
        dt = np.diff(grid)
        cum = np.zeros((n_grid, m), dtype=np.float64)
        cum[1:] = np.cumsum(0.5 * (lam_g[:-1] + lam_g[1:]) * dt[:, None], axis=0)
        per_dim: list[list[float]] = [[] for _ in range(m)]
        pooled: list[float] = []
        prev_lam = np.zeros(m, dtype=np.float64)
        for t_k, c_k in zip(seq.times, seq.types, strict=True):
            c = int(c_k)
            val = float(np.interp(t_k, grid, cum[:, c]))
            tau = max(val - prev_lam[c], 0.0)
            per_dim[c].append(tau)
            pooled.append(tau)
            prev_lam[c] = val
        return np.asarray(pooled), [np.asarray(v) for v in per_dim]


@dataclass
class ExpHawkesModel:
    """Multivariate exponential Hawkes MLE with per-source decay beta_j and L1 branching sparsity."""

    mu: np.ndarray  # (M,)
    alpha: np.ndarray  # (M, M)
    beta: np.ndarray  # (M, M)

    @property
    def branching_matrix(self) -> np.ndarray:
        return self.alpha / self.beta

    @property
    def spectral_radius(self) -> float:
        return branching_spectral_radius(self.alpha, self.beta)

    @classmethod
    def fit(
        cls,
        seq: EventSequence,
        l1_branch: float = 0.02,
        n_restarts: int = 2,
        seed: int = 0,
    ) -> ExpHawkesModel:
        """Fit (mu_i, alpha_ij, beta_source_j) via exact analytical-gradient L-BFGS-B."""
        m = seq.n_dims
        rng = np.random.default_rng(seed)
        counts = np.bincount(seq.types, minlength=m).astype(np.float64)
        base_rate = np.maximum(counts / max(seq.t_end, 1e-6), 1e-3)

        # Parameter vector: [mu (M), alpha (M*M), log_beta_src (M)]
        bounds = (
            [(1e-5, None)] * m
            + [(0.0, None)] * (m * m)
            + [(np.log(0.15), np.log(20.0))] * m
        )

        best_val = np.inf
        best_params = None

        for restart in range(n_restarts):
            if restart == 0:
                mu0 = 0.6 * base_rate
                beta0 = np.full(m, 2.0)
                alpha0 = np.full((m, m), 0.15)
                np.fill_diagonal(alpha0, 0.35)
            else:
                mu0 = base_rate * rng.uniform(0.35, 0.85, size=m)
                beta0 = rng.uniform(1.0, 4.0, size=m)
                alpha0 = rng.uniform(0.05, 0.4, size=(m, m))
            x0 = np.concatenate([mu0, alpha0.ravel(), np.log(beta0)])

            def obj(x: np.ndarray) -> tuple[float, np.ndarray]:
                mu = x[:m]
                alpha = x[m : m + m * m].reshape(m, m)
                log_b_src = x[m + m * m :]
                b_src = np.exp(log_b_src)
                beta = np.broadcast_to(b_src[None, :], (m, m)).copy()
                ll, g_mu, g_alpha, g_beta = exp_hawkes_ll_and_grad(
                    seq, mu, alpha, beta, l1_branch=l1_branch
                )
                g_log_b_src = np.sum(g_beta, axis=0) * b_src
                grad = np.concatenate([-g_mu, -g_alpha.ravel(), -g_log_b_src])
                return -float(ll), grad

            res = minimize(obj, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 250})
            if res.fun < best_val:
                best_val = float(res.fun)
                best_params = res.x

        assert best_params is not None
        mu_hat = best_params[:m]
        alpha_hat = best_params[m : m + m * m].reshape(m, m)
        b_src_hat = np.exp(best_params[m + m * m :])
        beta_hat = np.broadcast_to(b_src_hat[None, :], (m, m)).copy()
        return cls(mu=mu_hat, alpha=alpha_hat, beta=beta_hat)

    def log_likelihood(self, seq: EventSequence) -> float:
        ll, _, _, _ = exp_hawkes_ll_and_grad(seq, self.mu, self.alpha, self.beta, l1_branch=0.0)
        return ll

    def residuals(self, seq: EventSequence) -> tuple[np.ndarray, list[np.ndarray]]:
        return exp_hawkes_compensator_residuals(seq, self.mu, self.alpha, self.beta)

    def intensity_grid(self, seq: EventSequence, grid: np.ndarray) -> np.ndarray:
        return exp_hawkes_intensity_grid(seq, grid, self.mu, self.alpha, self.beta)


@dataclass
class MultiScaleHawkesModel:
    """Convex sum-of-exponentials Hawkes MLE over a fixed log-spaced decay bank."""

    mu: np.ndarray  # (M,)
    alphas: np.ndarray  # (R, M, M)
    betas: np.ndarray  # (R,)

    @property
    def branching_matrix(self) -> np.ndarray:
        return np.sum(self.alphas / self.betas[:, None, None], axis=0)

    @property
    def spectral_radius(self) -> float:
        g = self.branching_matrix
        return float(np.max(np.abs(np.linalg.eigvals(g))))

    @staticmethod
    def _ll_and_grad(
        seq: EventSequence,
        mu: np.ndarray,
        alphas: np.ndarray,
        betas: np.ndarray,
        l1_branch: float = 0.0,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        m = seq.n_dims
        r_count = len(betas)
        times = seq.times
        types = seq.types
        n = len(times)
        t_end = float(seq.t_end)

        r_states = np.zeros((r_count, m, m), dtype=np.float64)
        g_mu = np.full(m, -t_end, dtype=np.float64)
        g_alphas = np.zeros((r_count, m, m), dtype=np.float64)
        ll = -float(np.sum(mu) * t_end)

        if n > 0:
            prev_t = 0.0
            prev_c = -1
            for k in range(n):
                t_k = float(times[k])
                c_k = int(types[k])
                if k > 0:
                    dt = t_k - prev_t
                    r_states[:, :, prev_c] += 1.0
                    r_states *= np.exp(-betas[:, None, None] * dt)
                prev_t = t_k
                prev_c = c_k

                lam_c = float(mu[c_k] + np.sum(alphas[:, c_k, :] * r_states[:, c_k, :]))
                if lam_c <= 1e-18:
                    return -1e30, np.zeros_like(mu), np.zeros_like(alphas)
                inv_lam = 1.0 / lam_c
                ll += float(np.log(lam_c))
                g_mu[c_k] += inv_lam
                g_alphas[:, c_k, :] += r_states[:, c_k, :] * inv_lam

            rem = t_end - times
            for j in range(m):
                mask_j = types == j
                if not np.any(mask_j):
                    continue
                rem_j = rem[mask_j]
                for ri in range(r_count):
                    b = float(betas[ri])
                    integral_j = float(np.sum(1.0 - np.exp(-b * rem_j))) / b
                    ll -= float(np.sum(alphas[ri, :, j])) * integral_j
                    g_alphas[ri, :, j] -= integral_j

        if l1_branch > 0.0:
            ll -= l1_branch * float(np.sum(alphas / betas[:, None, None]))
            g_alphas -= l1_branch / betas[:, None, None]
        return ll, g_mu, g_alphas

    @classmethod
    def fit(
        cls,
        seq: EventSequence,
        betas: tuple[float, ...] = (0.12, 0.5, 2.0, 8.0),
        l1_branch: float = 0.02,
    ) -> MultiScaleHawkesModel:
        m = seq.n_dims
        beta_arr = np.asarray(betas, dtype=np.float64)
        r_count = len(beta_arr)
        counts = np.bincount(seq.types, minlength=m).astype(np.float64)
        base_rate = np.maximum(counts / max(seq.t_end, 1e-6), 1e-3)

        x0 = np.concatenate([0.6 * base_rate, np.full(r_count * m * m, 0.05)])
        bounds = [(1e-5, None)] * m + [(0.0, None)] * (r_count * m * m)

        def obj(x: np.ndarray) -> tuple[float, np.ndarray]:
            mu = x[:m]
            alphas = x[m:].reshape(r_count, m, m)
            ll, g_mu, g_a = cls._ll_and_grad(seq, mu, alphas, beta_arr, l1_branch=l1_branch)
            return -float(ll), np.concatenate([-g_mu, -g_a.ravel()])

        res = minimize(obj, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 250})
        return cls(mu=res.x[:m], alphas=res.x[m:].reshape(r_count, m, m), betas=beta_arr)

    def log_likelihood(self, seq: EventSequence) -> float:
        ll, _, _ = self._ll_and_grad(seq, self.mu, self.alphas, self.betas, l1_branch=0.0)
        return ll

    def residuals(self, seq: EventSequence) -> tuple[np.ndarray, list[np.ndarray]]:
        m = seq.n_dims
        r_count = len(self.betas)
        n = len(seq)
        if n == 0:
            return np.empty(0), [np.empty(0) for _ in range(m)]
        r_states = np.zeros((r_count, m, m), dtype=np.float64)
        g_mats = self.alphas / self.betas[:, None, None]
        acc = np.zeros(m, dtype=np.float64)
        per_dim: list[list[float]] = [[] for _ in range(m)]
        pooled: list[float] = []
        prev_t = 0.0
        prev_c = -1
        for k in range(n):
            t_k = float(seq.times[k])
            c_k = int(seq.types[k])
            dt = t_k - prev_t
            if dt > 0.0:
                u = r_states.copy()
                if prev_c >= 0:
                    u[:, :, prev_c] += 1.0
                decay = np.exp(-self.betas[:, None, None] * dt)
                acc += self.mu * dt + np.sum(g_mats * u * (1.0 - decay), axis=(0, 2))
                r_states = decay * u
            elif prev_c >= 0:
                r_states[:, :, prev_c] += 1.0
            tau = float(acc[c_k])
            per_dim[c_k].append(tau)
            pooled.append(tau)
            acc[c_k] = 0.0
            prev_t = t_k
            prev_c = c_k
        return np.asarray(pooled), [np.asarray(v) for v in per_dim]

    def intensity_grid(self, seq: EventSequence, grid: np.ndarray) -> np.ndarray:
        m = seq.n_dims
        r_count = len(self.betas)
        out = np.empty((len(grid), m), dtype=np.float64)
        r_states = np.zeros((r_count, m, m), dtype=np.float64)
        n = len(seq)
        idx = 0
        prev_t = 0.0
        for gi, t_q in enumerate(grid):
            t_q_f = float(t_q)
            while idx < n and seq.times[idx] < t_q_f:
                dt = float(seq.times[idx]) - prev_t
                if dt > 0.0:
                    r_states *= np.exp(-self.betas[:, None, None] * dt)
                r_states[:, :, int(seq.types[idx])] += 1.0
                prev_t = float(seq.times[idx])
                idx += 1
            dt = t_q_f - prev_t
            if dt > 0.0:
                r_states *= np.exp(-self.betas[:, None, None] * dt)
                prev_t = t_q_f
            out[gi] = self.mu + np.sum(self.alphas * r_states, axis=(0, 2))
        return out


# ---------------------------------------------------------------------------
# Exact Ogata modified thinning simulators (4 distinct stochastic regimes)
# ---------------------------------------------------------------------------


def simulate_exp_hawkes(
    mu: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    t_end: float,
    seed: int = 0,
) -> EventSequence:
    """Exact Ogata modified thinning for multivariate exponential Hawkes."""
    rng = np.random.default_rng(seed)
    m = len(mu)
    mu = np.asarray(mu, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    r_state = np.zeros((m, m), dtype=np.float64)
    t = 0.0
    times: list[float] = []
    types: list[int] = []

    while t < t_end:
        lam_vec = mu + np.sum(alpha * r_state, axis=1)
        lam_bar = float(np.sum(lam_vec))
        if lam_bar <= 1e-12:
            break
        dt = float(rng.exponential(1.0 / lam_bar))
        t_cand = t + dt
        if t_cand >= t_end:
            break
        r_state *= np.exp(-beta * dt)
        t = t_cand
        lam_cand = mu + np.sum(alpha * r_state, axis=1)
        total = float(np.sum(lam_cand))
        if rng.uniform(0.0, lam_bar) <= total:
            probs = lam_cand / total
            c = int(rng.choice(m, p=probs))
            times.append(t)
            types.append(c)
            r_state[:, c] += 1.0

    return EventSequence(np.asarray(times, dtype=np.float64), np.asarray(types, dtype=np.int64), t_end, m)


def simulate_power_law_hawkes(
    mu: float = 0.25,
    n_branch: float = 0.72,
    c: float = 0.08,
    p: float = 1.45,
    t_end: float = 600.0,
    seed: int = 0,
) -> EventSequence:
    """1D Omori/ETAS heavy-tailed Hawkes: phi(s) = n * (p - 1) * c^(p - 1) / (s + c)^p."""
    rng = np.random.default_rng(seed)
    coeff = n_branch * (p - 1.0) * (c ** (p - 1.0))
    t = 0.0
    times: list[float] = []
    times_arr = np.empty(0, dtype=np.float64)

    while t < t_end:
        if len(times) > 0:
            # Truncation-free exact sum (N is small enough ~600-2000 for instant numpy sum)
            lam_bar = float(mu + np.sum(coeff / ((t - times_arr + c) ** p)))
        else:
            lam_bar = float(mu)
        dt = float(rng.exponential(1.0 / lam_bar))
        t_cand = t + dt
        if t_cand >= t_end:
            break
        t = t_cand
        if len(times) > 0:
            lam_cand = float(mu + np.sum(coeff / ((t - times_arr + c) ** p)))
        else:
            lam_cand = float(mu)
        if rng.uniform(0.0, lam_bar) <= lam_cand:
            times.append(t)
            times_arr = np.asarray(times, dtype=np.float64)

    types = np.zeros(len(times), dtype=np.int64)
    return EventSequence(times_arr, types, t_end, 1)


def simulate_inhibitory_hawkes(
    mu: np.ndarray,
    alpha_neg: np.ndarray,
    beta: np.ndarray,
    scale: float = 0.25,
    t_end: float = 400.0,
    seed: int = 0,
) -> EventSequence:
    """Exact thinning for mutually inhibitory Hawkes with softplus(mu + alpha * R)."""
    rng = np.random.default_rng(seed)
    m = len(mu)
    if np.any(alpha_neg > 0):
        raise ValueError("alpha_neg must be <= 0 so softplus(mu) is an exact upper bound")
    r_state = np.zeros((m, m), dtype=np.float64)
    lam_max_vec = _softplus(mu, scale=scale)
    lam_bar = float(np.sum(lam_max_vec))
    t = 0.0
    times: list[float] = []
    types: list[int] = []

    while t < t_end:
        dt = float(rng.exponential(1.0 / lam_bar))
        t_cand = t + dt
        if t_cand >= t_end:
            break
        r_state *= np.exp(-beta * dt)
        t = t_cand
        lam_cand = _softplus(mu + np.sum(alpha_neg * r_state, axis=1), scale=scale)
        total = float(np.sum(lam_cand))
        if rng.uniform(0.0, lam_bar) <= total:
            probs = lam_cand / total
            c = int(rng.choice(m, p=probs))
            times.append(t)
            types.append(c)
            r_state[:, c] += 1.0

    return EventSequence(np.asarray(times, dtype=np.float64), np.asarray(types, dtype=np.int64), t_end, m)


def simulate_diurnal_poisson(
    mu: np.ndarray,
    amp: float = 0.85,
    period: float = 20.0,
    phases: np.ndarray | None = None,
    t_end: float = 400.0,
    seed: int = 0,
) -> EventSequence:
    """2D non-homogeneous Poisson with sinusoidal diurnal seasonality (zero self-excitation)."""
    rng = np.random.default_rng(seed)
    m = len(mu)
    if phases is None:
        phases = np.linspace(0.0, 0.7, m)
    lam_bar = float(np.sum(mu) * (1.0 + amp))
    omega = 2.0 * np.pi / period
    t = 0.0
    times: list[float] = []
    types: list[int] = []

    while t < t_end:
        dt = float(rng.exponential(1.0 / lam_bar))
        t_cand = t + dt
        if t_cand >= t_end:
            break
        t = t_cand
        lam_cand = mu * (1.0 + amp * np.sin(omega * t + phases))
        total = float(np.sum(lam_cand))
        if rng.uniform(0.0, lam_bar) <= total:
            probs = lam_cand / total
            c = int(rng.choice(m, p=probs))
            times.append(t)
            types.append(c)

    return EventSequence(np.asarray(times, dtype=np.float64), np.asarray(types, dtype=np.int64), t_end, m)


def cascade_4d_params() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ground-truth sparse 4-node directed cascade with feedback loop."""
    mu = np.array([0.45, 0.20, 0.15, 0.18], dtype=np.float64)
    g_true = np.array(
        [
            [0.20, 0.00, 0.00, 0.25],
            [0.48, 0.18, 0.00, 0.00],
            [0.22, 0.42, 0.00, 0.00],
            [0.00, 0.00, 0.50, 0.15],
        ],
        dtype=np.float64,
    )
    beta_src = np.array([1.8, 2.4, 2.8, 1.6], dtype=np.float64)
    beta = np.broadcast_to(beta_src[None, :], (4, 4)).copy()
    alpha = g_true * beta
    return mu, alpha, beta


def make_regime(name: str, t_end: float | None = None, seed: int = 0) -> tuple[EventSequence, dict]:
    """Generate a standardized synthetic regime sequence and ground-truth metadata."""
    if name == "cascade_4d":
        dur = 900.0 if t_end is None else t_end
        mu, alpha, beta = cascade_4d_params()
        seq = simulate_exp_hawkes(mu, alpha, beta, t_end=dur, seed=seed)
        return seq, {
            "name": name,
            "mu": mu,
            "alpha": alpha,
            "beta": beta,
            "branching": alpha / beta,
            "spectral_radius": branching_spectral_radius(alpha, beta),
        }
    if name == "power_law":
        dur = 1200.0 if t_end is None else t_end
        seq = simulate_power_law_hawkes(mu=0.30, n_branch=0.72, c=0.06, p=1.40, t_end=dur, seed=seed)
        return seq, {"name": name, "n_branch": 0.72, "c": 0.06, "p": 1.40, "mu": 0.30}
    if name == "inhibitory_2d":
        dur = 600.0 if t_end is None else t_end
        mu = np.array([2.8, 2.8], dtype=np.float64)
        alpha_neg = np.array([[-2.6, -2.4], [-2.4, -2.6]], dtype=np.float64)
        beta = np.full((2, 2), 2.5, dtype=np.float64)
        seq = simulate_inhibitory_hawkes(mu, alpha_neg, beta, scale=0.25, t_end=dur, seed=seed)
        return seq, {"name": name, "mu": mu, "alpha_neg": alpha_neg, "beta": beta, "scale": 0.25}
    if name == "diurnal_poisson":
        dur = 600.0 if t_end is None else t_end
        mu = np.array([0.8, 0.7], dtype=np.float64)
        phases = np.array([0.0, 0.5], dtype=np.float64)
        seq = simulate_diurnal_poisson(mu, amp=0.85, period=20.0, phases=phases, t_end=dur, seed=seed)
        return seq, {
            "name": name,
            "mu": mu,
            "amp": 0.85,
            "period": 20.0,
            "phases": phases,
            "branching": np.zeros((2, 2)),
            "spectral_radius": 0.0,
        }
    raise ValueError(f"Unknown regime: {name}")
