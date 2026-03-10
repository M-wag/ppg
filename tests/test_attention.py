import pytest
import torch
import math
from ppg import AttentionMixture


B, N, D = 4, 3, 8
STD = 2.0
EPS = 1e-8


@pytest.fixture
def means():
    return torch.randn(B, N, D)


@pytest.fixture
def x():
    return torch.randn(B, D)


@pytest.fixture
def attn_module(means):
    return AttentionMixture(means, std=STD)


class TestAttentionWeights:

    def test_weights_sum_to_one(self, attn_module, x):
        attn = attn_module(x)
        assert torch.allclose(attn.sum(dim=-1), torch.ones(B), atol=1e-5)

    def test_weights_non_negative_and_less_than_one(self, attn_module, x):
        attn = attn_module(x)
        assert torch.all(attn >= 0)
        assert torch.all(attn < 1)

    def test_highest_weight_for_closest_mean(self, means, x):
        attn_mod = AttentionMixture(means, std=STD)
        attn = attn_mod(x)
        # L2 distance from each x to each mean
        dists = (means - x.unsqueeze(1)).pow(2).flatten(2).sum(dim=-1)  # (B, N)
        assert torch.equal(attn.argmax(dim=-1), dists.argmin(dim=-1))

    def test_equidistant_means_give_uniform_attention(self):
        # Place N means on a circle of radius r centered at the origin
        n = 4
        angles = torch.linspace(0, 2 * math.pi, n + 1)[:n]
        circle = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)  # (N, 2)
        means = circle.unsqueeze(0)  # (B=1, N, D=2)
        x = torch.zeros(1, 2)  # origin
        attn = AttentionMixture(means, std=STD)(x)
        expected = torch.full((1, n), 1.0 / n)
        assert torch.allclose(attn, expected, atol=1e-5)

    def test_single_component_weight_is_one(self):
        means = torch.randn(B, 1, D)
        attn = AttentionMixture(means, std=STD)(torch.randn(B, D))
        assert torch.allclose(attn, torch.ones(B, 1), atol=1e-5)

    def test_temperature_sharpens_attention(self, means, x):
        attn_sharp = AttentionMixture(means, std=STD, T=0.01)(x)
        attn_flat = AttentionMixture(means, std=STD, T=100.0)(x)
        assert torch.all(attn_sharp.max(dim=-1).values > attn_flat.max(dim=-1).values)


class TestPassDiff:

    def test_pass_diff_consistent(self, means, x):
        attn_auto = AttentionMixture(means, std=STD, pass_diff=False)(x)
        diff = means - x.unsqueeze(1)
        attn_manual = AttentionMixture(means, std=STD, pass_diff=True)(diff)
        assert torch.allclose(attn_auto, attn_manual, atol=1e-5)


class TestHigherRankData:

    @pytest.mark.parametrize("data_shape", [(D,), (3, 4, 4)])
    def test_output_shape_is_B_N(self, data_shape):
        means = torch.randn(B, N, *data_shape)
        x = torch.randn(B, *data_shape)
        attn = AttentionMixture(means, std=STD)(x)
        assert attn.shape == (B, N)


class TestMahalanobis:

    def test_matches_analytical_formula(self):
        diff = torch.randn(2, 3, 5)  # (B, N, D)
        std = 3.0
        attn_mod = AttentionMixture(torch.randn(2, 3, 5), std=std)
        result = attn_mod.mahalanobis(diff)
        expected = (diff.pow(2).sum(dim=-1) / (std ** 2 + EPS)).sqrt()
        assert torch.allclose(result, expected, atol=1e-5)

    def test_higher_rank_data(self):
        diff = torch.randn(2, 3, 4, 8, 8)  # (B, N, C, H, W)
        attn_mod = AttentionMixture(torch.randn(2, 3, 4, 8, 8), std=STD)
        result = attn_mod.mahalanobis(diff)
        assert result.shape == (2, 3)
        # Should equal flattened version
        diff_flat = diff.flatten(2)
        expected = (diff_flat.pow(2).sum(dim=-1) / (STD ** 2 + EPS)).sqrt()
        assert torch.allclose(result, expected, atol=1e-5)


class TestNormalize:

    def test_sqrt_d_scales_by_dimensionality(self):
        means = torch.randn(B, N, D)
        x = torch.randn(B, D)
        attn_none = AttentionMixture(means, std=STD, normalize=None)(x)
        attn_sqrt = AttentionMixture(means, std=STD, normalize="sqrt_d")(x)
        # Results should differ
        assert not torch.allclose(attn_none, attn_sqrt)
        # Manually verify: recompute with sqrt_d scaling
        diff = means - x.unsqueeze(1)
        mahal = AttentionMixture(means, std=STD).mahalanobis(diff)
        mahal_sq_scaled = mahal.pow(2) / (D ** 0.5)
        logits = -0.5 * mahal_sq_scaled
        expected = torch.nn.functional.softmax(logits, dim=-1)
        assert torch.allclose(attn_sqrt, expected, atol=1e-5)

    def test_std_makes_attention_more_uniform(self):
        # Create means with widely varying distances
        means = torch.zeros(1, 3, 4)
        means[0, 0] = 0.1   # very close
        means[0, 1] = 10.0  # far
        means[0, 2] = 100.0 # very far
        x = torch.zeros(1, 4)
        attn_none = AttentionMixture(means, std=STD, normalize=None)(x)
        attn_std = AttentionMixture(means, std=STD, normalize="std")(x)
        # std normalization should produce more uniform attention
        # (smaller gap between max and min weights)
        spread_none = attn_none.max(dim=-1).values - attn_none.min(dim=-1).values
        spread_std = attn_std.max(dim=-1).values - attn_std.min(dim=-1).values
        assert torch.all(spread_std < spread_none)
