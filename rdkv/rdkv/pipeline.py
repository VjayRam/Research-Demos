"""Sec 7 / Algorithm 1 Stages 1-3 (spec): the three-stage allocation
pipeline, run once per layer-head pair immediately after prefill.

This module stops at producing the per-token V bit-widths and per-channel
K bit-widths (Stages 1-3). Stage 4 (TriZone packing, Algorithm 1's final
stage) lives in rdkv.trizone (pack_trizone), consuming this module's
AllocationResult; packed decode lives in rdkv.decode and, for the fused
GPU kernel, rdkv.kernel.fused_decode.
"""

from dataclasses import dataclass

import torch

from .mckp import mckp_bisect
from .weights import channel_weight_k, token_weight_v

DEFAULT_OBS_WINDOW = 32
DEFAULT_POOL_KERNEL = 5


@dataclass
class AllocationResult:
    """Output of RDKVAllocator.allocate for one (layer, head) pair."""

    b_v: torch.Tensor  # (T,) per-token V bit-widths, hardware set {0,2,4,8,16}
    b_k: torch.Tensor  # (d,) per-channel K bit-widths, hardware set {0,2,4,8,16}
    kept_tokens: torch.Tensor  # long tensor of token indices where b_v > 0
    w_t: torch.Tensor  # (T,) raw token weights (Eq. 2)
    w_c: torch.Tensor  # (d,) raw channel weights (Eq. 4)


class RDKVAllocator:
    """Orchestrates Stage 1 (weighting) -> Stage 2 (V allocation) ->
    Stage 3 (K allocation on kept tokens only), per spec Sec 7 / Algorithm 1.

    Defaults to Algorithm 1 / Appendix B hyperparameters (obs_window=32,
    pool_kernel=5). Uses sigma_u = 1 by default unless sigma_v / sigma_k are
    supplied.
    """

    def __init__(
        self,
        obs_window: int | None = DEFAULT_OBS_WINDOW,
        pool_kernel: int | None = DEFAULT_POOL_KERNEL,
    ) -> None:
        self.obs_window = obs_window
        self.pool_kernel = pool_kernel

    def allocate(
        self,
        attn: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        b_tok: float,
        sigma_v: torch.Tensor | None = None,
        sigma_k: torch.Tensor | None = None,
        mckp_kwargs: dict | None = None,
    ) -> AllocationResult:
        """attn: (n_queries, T) or GQA (g, n_queries, T) post-softmax attention
        weights. q: (T_q, d) or (g, T_q, d). k: (T, d).
        b_tok: per-head budget in FP16-equivalent tokens (spec Sec 7).
        """
        mckp_kwargs = mckp_kwargs or {}
        T = attn.shape[-1]
        d = k.shape[-1]

        # Stage 1: weight computation (with observation window, GQA reduction,
        # and AvgPool1d smoothing per Algorithm 1 / Appendix B).
        w_t = token_weight_v(attn, obs_window=self.obs_window, pool_kernel=self.pool_kernel)
        w_c = channel_weight_k(q, k)
        if sigma_v is None:
            sigma_v = torch.ones_like(w_t)
        if sigma_k is None:
            sigma_k = torch.ones_like(w_c)

        # Stage 2: V-side token allocation. B_head = 2*b_tok*d*16 (Sec 7);
        # B_V = B_K = B_head/2; B_bar_V = B_V/d in summed-bit-width units.
        b_head = 2.0 * b_tok * d * 16.0
        b_v_budget = b_head / 2.0
        b_v_bar = b_v_budget / d
        target_avg_v = b_v_bar / T
        b_v, _ = mckp_bisect(w_t, sigma_v, target_avg_bits=target_avg_v, **mckp_kwargs)
        kept_tokens = torch.nonzero(b_v > 0, as_tuple=True)[0]

        # Stage 3: K-side channel allocation, denominator rescaled by
        # |T_kept| (Sec 7). If every token was evicted, there is nothing
        # left to allocate K bits for; return an all-zero K allocation
        # rather than dividing by zero.
        n_kept = kept_tokens.shape[0]
        if n_kept == 0:
            b_k = torch.zeros(d, dtype=torch.long, device=q.device)
        else:
            b_k_budget = b_head / 2.0
            k_avg = b_k_budget / (n_kept * d)
            b_k, _ = mckp_bisect(w_c, sigma_k, target_avg_bits=k_avg, **mckp_kwargs)

        return AllocationResult(b_v=b_v, b_k=b_k, kept_tokens=kept_tokens, w_t=w_t, w_c=w_c)
