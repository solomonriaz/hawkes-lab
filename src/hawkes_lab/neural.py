"""Compact continuous-time Neural Hawkes model (Mei & Eisner style) in PyTorch.

Between events, the cell state decays exponentially toward an event-conditioned
steady state c_bar at learned per-unit rates delta > 0. Intensity is mapped through
softplus, so unlike linear excitatory Hawkes, Neural Hawkes can represent BOTH
self-excitation and signed inhibitory suppression.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .hawkes import EventSequence


class NeuralHawkesNet(nn.Module):
    """Continuous-time decaying-cell LSTM with signed softplus intensity head."""

    def __init__(self, n_dims: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.n_dims = n_dims
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Linear(n_dims + 1, 7 * hidden_dim)
        self.hh_proj = nn.Linear(hidden_dim, 7 * hidden_dim, bias=False)
        self.head = nn.Linear(hidden_dim, n_dims)
        nn.init.constant_(self.head.bias, -0.5)
        # Encourage mild positive decay rates initially
        with torch.no_grad():
            self.in_proj.bias[6 * hidden_dim : 7 * hidden_dim].fill_(0.5)

    def step_cell(
        self,
        evt_feat: torch.Tensor,
        h_prev: torch.Tensor,
        c_prev: torch.Tensor,
        c_bar_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gates = self.in_proj(evt_feat) + self.hh_proj(h_prev)
        i, f, z, o, i_bar, f_bar, d = gates.chunk(7, dim=-1)
        i_g = torch.sigmoid(i)
        f_g = torch.sigmoid(f)
        z_g = torch.tanh(z)
        o_g = torch.sigmoid(o)
        i_b = torch.sigmoid(i_bar)
        f_b = torch.sigmoid(f_bar)
        delta = F.softplus(d) + 1e-3

        c_new = f_g * c_prev + i_g * z_g
        c_bar_new = f_b * c_bar_prev + i_b * z_g
        return c_new, c_bar_new, o_g, delta

    def intensity_from_state(
        self,
        c_new: torch.Tensor,
        c_bar_new: torch.Tensor,
        o_g: torch.Tensor,
        delta: torch.Tensor,
        elapsed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute lambda(t_k + elapsed) and h(t_k + elapsed)."""
        decay = torch.exp(-delta * elapsed)
        c_t = c_bar_new + (c_new - c_bar_new) * decay
        h_t = o_g * torch.tanh(c_t)
        lam_t = F.softplus(self.head(h_t)) + 1e-5
        return lam_t, h_t


def _make_windows(
    seq: EventSequence,
    win_len: int = 64,
    stride: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunk an event sequence into overlapping fixed-length training windows."""
    n = len(seq)
    if n < 4:
        raise ValueError("Sequence too short for NeuralHawkes training")
    win_len = min(win_len, n - 1)
    dts = np.empty(n, dtype=np.float32)
    dts[0] = float(seq.times[0])
    dts[1:] = np.diff(seq.times).astype(np.float32)
    dts = np.maximum(dts, 1e-6)
    types = seq.types.astype(np.int64)

    # Pairs: at step s, feed (type[s], log1p(dt[s])), predict interval dt[s+1] and event type[s+1]
    starts = list(range(0, max(1, n - win_len), stride))
    if starts[-1] != n - 1 - win_len and n - 1 - win_len >= 0:
        starts.append(n - 1 - win_len)

    in_types = np.stack([types[s : s + win_len] for s in starts])
    in_dts = np.stack([dts[s : s + win_len] for s in starts])
    tgt_types = np.stack([types[s + 1 : s + 1 + win_len] for s in starts])
    tgt_dts = np.stack([dts[s + 1 : s + 1 + win_len] for s in starts])

    one_hot = np.eye(seq.n_dims, dtype=np.float32)[in_types]
    feats = np.concatenate([one_hot, np.log1p(in_dts)[:, :, None]], axis=-1)
    return (
        torch.from_numpy(feats),
        torch.from_numpy(tgt_types),
        torch.from_numpy(tgt_dts),
    )


@dataclass
class NeuralHawkesModel:
    """Trained continuous-time Neural Hawkes wrapper with exact-grid eval & KS diagnostics."""

    net: NeuralHawkesNet
    n_dims: int
    burn_in: int = 8

    @classmethod
    def fit(
        cls,
        seq: EventSequence,
        hidden_dim: int = 32,
        win_len: int = 64,
        stride: int = 32,
        epochs: int = 90,
        lr: float = 4e-3,
        n_quad: int = 8,
        seed: int = 0,
    ) -> NeuralHawkesModel:
        torch.manual_seed(seed)
        np.random.seed(seed)
        feats, tgt_types, tgt_dts = _make_windows(seq, win_len=win_len, stride=stride)
        n_win, length, _ = feats.shape
        burn_in = min(8, length // 4)

        net = NeuralHawkesNet(n_dims=seq.n_dims, hidden_dim=hidden_dim)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        # Midpoint quadrature nodes on (0, 1)
        u_nodes = (torch.arange(n_quad, dtype=torch.float32) + 0.5) / n_quad  # (K,)
        batch_size = min(32, n_win)

        net.train()
        for _ in range(epochs):
            perm = torch.randperm(n_win)
            for start in range(0, n_win, batch_size):
                idx = perm[start : start + batch_size]
                x = feats[idx]  # (B, L, D+1)
                y_c = tgt_types[idx]  # (B, L)
                y_dt = tgt_dts[idx]  # (B, L)
                bsz = x.shape[0]

                h = torch.zeros(bsz, hidden_dim)
                c = torch.zeros(bsz, hidden_dim)
                c_bar = torch.zeros(bsz, hidden_dim)

                c_list, cb_list, o_list, d_list = [], [], [], []
                for step in range(length):
                    c, c_bar, o_g, delta = net.step_cell(x[:, step, :], h, c, c_bar)
                    c_list.append(c)
                    cb_list.append(c_bar)
                    o_list.append(o_g)
                    d_list.append(delta)
                    # Advance h to next event time
                    decay_end = torch.exp(-delta * y_dt[:, step : step + 1])
                    h = o_g * torch.tanh(c_bar + (c - c_bar) * decay_end)

                c_all = torch.stack(c_list, dim=1)[:, burn_in:]  # (B, L', H)
                cb_all = torch.stack(cb_list, dim=1)[:, burn_in:]
                o_all = torch.stack(o_list, dim=1)[:, burn_in:]
                d_all = torch.stack(d_list, dim=1)[:, burn_in:]
                dt_all = y_dt[:, burn_in:]  # (B, L')
                yc_all = y_c[:, burn_in:]  # (B, L')

                # Event log-intensity at t_{k+1}^-
                lam_end, _ = net.intensity_from_state(c_all, cb_all, o_all, d_all, dt_all.unsqueeze(-1))
                lam_tgt = lam_end.gather(-1, yc_all.unsqueeze(-1)).squeeze(-1)
                log_evt = torch.log(lam_tgt + 1e-8)

                # Vectorized quadrature integral over (t_k, t_{k+1})
                s_quad = dt_all.unsqueeze(-1) * u_nodes.view(1, 1, n_quad)  # (B, L', K)
                lam_q, _ = net.intensity_from_state(
                    c_all.unsqueeze(2),
                    cb_all.unsqueeze(2),
                    o_all.unsqueeze(2),
                    d_all.unsqueeze(2),
                    s_quad.unsqueeze(-1),
                )  # (B, L', K, M)
                integral = lam_q.sum(dim=-1).mean(dim=-1) * dt_all  # (B, L')
                loss = (integral - log_evt).mean()

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

        net.eval()
        return cls(net=net, n_dims=seq.n_dims, burn_in=burn_in)

    @torch.no_grad()
    def _rollout_intervals(
        self, seq: EventSequence, n_quad: int = 12
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Compute per-interval log-intensity at arrival, integral vector per dim, and tail integral."""
        n = len(seq)
        m = self.n_dims
        if n == 0:
            return np.empty(0), np.empty((0, m)), 0.0

        dts = np.empty(n, dtype=np.float32)
        dts[0] = float(seq.times[0])
        dts[1:] = np.diff(seq.times).astype(np.float32)
        dts = np.maximum(dts, 1e-6)
        u_nodes = (torch.arange(n_quad, dtype=torch.float32) + 0.5) / n_quad

        h = torch.zeros(1, self.net.hidden_dim)
        c = torch.zeros(1, self.net.hidden_dim)
        c_bar = torch.zeros(1, self.net.hidden_dim)

        log_evts = np.zeros(n, dtype=np.float64)
        integrals = np.zeros((n, m), dtype=np.float64)

        # First interval [0, t_0] uses initial zero state
        lam0 = F.softplus(self.net.head(h)).squeeze(0).numpy().astype(np.float64) + 1e-5
        log_evts[0] = float(np.log(lam0[int(seq.types[0])]))
        integrals[0] = lam0 * float(seq.times[0])

        o_g = torch.zeros(1, self.net.hidden_dim)
        delta = torch.ones(1, self.net.hidden_dim)
        for k in range(n):
            feat = torch.zeros(1, m + 1)
            feat[0, int(seq.types[k])] = 1.0
            feat[0, m] = float(np.log1p(dts[k]))
            c, c_bar, o_g, delta = self.net.step_cell(feat, h, c, c_bar)

            if k < n - 1:
                dt_next = torch.tensor([[float(dts[k + 1])]])
                lam_end, h = self.net.intensity_from_state(c, c_bar, o_g, delta, dt_next)
                log_evts[k + 1] = float(torch.log(lam_end[0, int(seq.types[k + 1])] + 1e-8))

                s_quad = dt_next.unsqueeze(-1) * u_nodes.view(1, n_quad, 1)  # (1, K, 1)
                lam_q, _ = self.net.intensity_from_state(
                    c.unsqueeze(1), c_bar.unsqueeze(1), o_g.unsqueeze(1), delta.unsqueeze(1), s_quad
                )
                integrals[k + 1] = (lam_q[0].mean(dim=0) * float(dts[k + 1])).numpy().astype(np.float64)

        tail = float(seq.t_end - seq.times[-1])
        tail_int = 0.0
        if tail > 0.0:
            s_q = tail * u_nodes.view(1, n_quad, 1)
            lam_q, _ = self.net.intensity_from_state(
                c.unsqueeze(1), c_bar.unsqueeze(1), o_g.unsqueeze(1), delta.unsqueeze(1), s_q
            )
            tail_int = float((lam_q[0].sum(dim=-1).mean() * tail).item())

        return log_evts, integrals, tail_int

    def log_likelihood(self, seq: EventSequence, n_quad: int = 12) -> float:
        if len(seq) == 0:
            return 0.0
        log_evts, integrals, tail_int = self._rollout_intervals(seq, n_quad=n_quad)
        return float(np.sum(log_evts) - np.sum(integrals) - tail_int)

    def residuals(self, seq: EventSequence, n_quad: int = 12) -> tuple[np.ndarray, list[np.ndarray]]:
        _, integrals, _ = self._rollout_intervals(seq, n_quad=n_quad)
        m = self.n_dims
        acc = np.zeros(m, dtype=np.float64)
        per_dim: list[list[float]] = [[] for _ in range(m)]
        pooled: list[float] = []
        for k in range(len(seq)):
            acc += integrals[k]
            c_k = int(seq.types[k])
            tau = float(acc[c_k])
            per_dim[c_k].append(tau)
            pooled.append(tau)
            acc[c_k] = 0.0
        return np.asarray(pooled), [np.asarray(v) for v in per_dim]

    @torch.no_grad()
    def intensity_grid(self, seq: EventSequence, grid: np.ndarray) -> np.ndarray:
        m = self.n_dims
        out = np.empty((len(grid), m), dtype=np.float64)
        h = torch.zeros(1, self.net.hidden_dim)
        c = torch.zeros(1, self.net.hidden_dim)
        c_bar = torch.zeros(1, self.net.hidden_dim)
        o_g = torch.zeros(1, self.net.hidden_dim)
        delta = torch.ones(1, self.net.hidden_dim)
        has_event = False
        prev_t = 0.0
        idx = 0
        n = len(seq)

        for gi, t_q in enumerate(grid):
            t_qf = float(t_q)
            while idx < n and seq.times[idx] < t_qf:
                dt = max(float(seq.times[idx]) - prev_t, 1e-6)
                if has_event:
                    _, h = self.net.intensity_from_state(c, c_bar, o_g, delta, torch.tensor([[dt]]))
                feat = torch.zeros(1, m + 1)
                feat[0, int(seq.types[idx])] = 1.0
                feat[0, m] = float(np.log1p(dt))
                c, c_bar, o_g, delta = self.net.step_cell(feat, h, c, c_bar)
                has_event = True
                prev_t = float(seq.times[idx])
                idx += 1
            if not has_event:
                out[gi] = (F.softplus(self.net.head(h))[0].numpy() + 1e-5).astype(np.float64)
            else:
                dt_q = torch.tensor([[max(t_qf - prev_t, 0.0)]])
                lam_q, _ = self.net.intensity_from_state(c, c_bar, o_g, delta, dt_q)
                out[gi] = lam_q[0].numpy().astype(np.float64)
        return out
