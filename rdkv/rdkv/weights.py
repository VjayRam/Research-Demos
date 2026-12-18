"""Propositions 3.1, 3.2, and Bennett's approximation (spec Sec 2-4):
per-unit weight computation for the V-cache token weight w_t, K-cache
channel weight w_c, and quantization hardness sigma_u.
"""

import math

import torch
import torch.nn.functional as F


def token_weight_v(
    attn: torch.Tensor,
    obs_window: int | None = None,
    pool_kernel: int | None = None,
) -> torch.Tensor:
    """Algorithm 1 Stage 1 / Eq. (2): w_t := AvgPool1d(sum_{tau,g} a_{tau,g,t}, w).

    attn: (n_queries, T) for MHA or (g, n_queries, T) for GQA post-softmax
    attention weights. If obs_window is given, slices the last obs_window
    queries before summing over query (and GQA group) dimensions. If
    pool_kernel > 1, applies symmetric 1-D average pooling preserving length T.
    """
    if attn.ndim not in (2, 3):
        raise ValueError(f"attn must be 2-D or 3-D, got shape {tuple(attn.shape)}")
    if obs_window is not None:
        if obs_window <= 0:
            raise ValueError(f"obs_window must be positive, got {obs_window}")
        attn = attn[..., -obs_window:, :]

    reduce_dims = (0,) if attn.ndim == 2 else (0, 1)
    w_t = attn.sum(dim=reduce_dims)

    if pool_kernel is not None and pool_kernel > 1:
        if pool_kernel % 2 == 0:
            raise ValueError(f"pool_kernel must be odd to preserve length T, got {pool_kernel}")
        if w_t.numel() > 0:
            w_t = F.avg_pool1d(
                w_t.view(1, 1, -1),
                kernel_size=pool_kernel,
                stride=1,
                padding=pool_kernel // 2,
                count_include_pad=False,
            ).view(-1)

    return w_t


def total_variation_after_eviction(attn_row: torch.Tensor, evict_idx: int) -> float:
    """Verifies Proposition 3.1: TV(a_tau, a_hat_tau) == a_{tau,t} exactly,
    for a single query's attention row, when token evict_idx is evicted
    and the rest renormalize per Eq. (1).

    This is a verification helper (used to reproduce the spec Sec 11 hand
    check), not part of the production weight-computation path -- w_t
    (token_weight_v) already IS the TV distance per unit, by the theorem.
    """
    evicted_mass = attn_row[evict_idx].item()
    renorm = attn_row.clone()
    renorm[evict_idx] = 0.0
    renorm = renorm / (1.0 - evicted_mass)
    tv = 0.5 * torch.abs(attn_row - renorm).sum().item()
    return tv


def channel_weight_k(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Eq. (4): w_c := (1/sqrt(d)) * ||Q[:,c]||_2 * ||K[:,c]||_2.

    q: (T_q, d) or GQA (g, T_q, d) query tensor; k: (T, d) key tensor for
    one KV head. Returns a (d,) tensor, one weight per channel.
    """
    if q.ndim not in (2, 3):
        raise ValueError(f"q must be 2-D or 3-D, got shape {tuple(q.shape)}")
    if k.ndim != 2:
        raise ValueError(f"k must be 2-D, got shape {tuple(k.shape)}")
    if q.shape[-1] != k.shape[-1]:
        raise ValueError(f"q and k must share head_dim, got {q.shape[-1]} vs {k.shape[-1]}")
    d = k.shape[-1]
    q_norms = torch.norm(q.reshape(-1, d), dim=0)  # (d,)
    k_norms = torch.norm(k, dim=0)  # (d,)
    return (q_norms * k_norms) / math.sqrt(d)


def bennett_sigma(dynamic_range: torch.Tensor) -> torch.Tensor:
    """sigma_u := R_u / (2*sqrt(3)) (spec Sec 4, Bennett's high-rate
    approximation). dynamic_range is R_u, any shape."""
    return dynamic_range / (2.0 * math.sqrt(3.0))
