import math

import torch

from rdkv.weights import bennett_sigma, channel_weight_k, token_weight_v, total_variation_after_eviction


def test_token_weight_is_sum_over_queries():
    # Eq. (2): w_t := sum_tau a_{tau,t}. attn shape (n_queries, T).
    attn = torch.tensor([[0.5, 0.3, 0.15, 0.05], [0.2, 0.2, 0.3, 0.3]])
    w_t = token_weight_v(attn)
    expected = torch.tensor([0.7, 0.5, 0.45, 0.35])
    assert torch.allclose(w_t, expected)


def test_token_weight_single_query_collapses_to_attn_row():
    # Spec Sec 11: with only one query, w_t = a_{tau,t} directly.
    attn = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    w_t = token_weight_v(attn)
    assert torch.allclose(w_t, attn[0])


def test_proposition_3_1_total_variation_equals_evicted_attention_mass():
    # Spec Sec 11 worked example: evicting token 1 (a=0.5) from
    # a_tau = [0.5, 0.3, 0.15, 0.05] gives TV distance exactly 0.5.
    a_tau = torch.tensor([0.5, 0.3, 0.15, 0.05])
    tv = total_variation_after_eviction(a_tau, evict_idx=0)
    assert math.isclose(tv, 0.5, rel_tol=1e-6)
    assert math.isclose(tv, a_tau[0].item(), rel_tol=1e-6)


def test_channel_weight_matches_worked_example():
    # Spec Sec 11: d=2, T=4.
    q = torch.tensor([[1.0, 0.3], [0.0, 0.9], [1.0, 0.2], [0.5, 0.1]])  # (T, d)
    k = torch.tensor([[0.8, 0.5], [0.6, 0.5], [0.4, 0.5], [0.2, 0.5]])  # (T, d)
    w_c = channel_weight_k(q, k)
    expected = torch.tensor([1.1619, 0.6893])
    assert torch.allclose(w_c, expected, atol=1e-3)


def test_bennett_sigma_formula():
    # sigma_u := R_u / (2*sqrt(3))
    dynamic_range = torch.tensor([2.0 * 2 * math.sqrt(3), 6.0])
    sigma = bennett_sigma(dynamic_range)
    expected = torch.tensor([2.0, 6.0 / (2 * math.sqrt(3))])
    assert torch.allclose(sigma, expected)


def test_token_weight_v_obs_window_slices_last_queries():
    attn = torch.tensor(
        [
            [0.9, 0.1, 0.0, 0.0],
            [0.1, 0.2, 0.3, 0.4],
            [0.0, 0.1, 0.4, 0.5],
        ]
    )
    w_t = token_weight_v(attn, obs_window=2)
    expected = torch.tensor([0.1, 0.3, 0.7, 0.9])
    assert torch.allclose(w_t, expected)


def test_token_weight_v_gqa_3d_sums_over_group_and_queries():
    attn = torch.tensor(
        [
            [[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]],
            [[0.4, 0.4, 0.2], [0.2, 0.3, 0.5]],
        ]
    )  # (g=2, n_queries=2, T=3)
    w_t = token_weight_v(attn, obs_window=1)
    # Last query across both GQA heads: [0.1, 0.2, 0.7] + [0.2, 0.3, 0.5]
    expected = torch.tensor([0.3, 0.5, 1.2])
    assert torch.allclose(w_t, expected)


def test_token_weight_v_avg_pool1d_preserves_length_and_smooths_spike():
    attn = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])  # T=6
    w_t = token_weight_v(attn, pool_kernel=3)
    assert w_t.shape == (6,)
    # Spike at index 2 spreads to neighbors [1, 2, 3] -> 1/3 each.
    expected = torch.tensor([0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0])
    assert torch.allclose(w_t, expected)

    # Edge case: T < pool_kernel preserves length T=3.
    short_attn = torch.tensor([[0.0, 1.0, 0.0]])
    w_short = token_weight_v(short_attn, pool_kernel=5)
    assert w_short.shape == (3,)
    assert torch.allclose(w_short, torch.tensor([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]))


def test_channel_weight_k_supports_gqa_3d_and_windowed_q():
    q = torch.randn(4, 3, 5)  # (g=4, T_q=3, d=5)
    k = torch.randn(10, 5)  # (T=10, d=5)
    w_c = channel_weight_k(q, k)
    assert w_c.shape == (5,)
    expected = (torch.norm(q.reshape(-1, 5), dim=0) * torch.norm(k, dim=0)) / math.sqrt(5)
    assert torch.allclose(w_c, expected)
