import pytest 
import torch
import torch.nn.functional as F
from ppg import NoiseGate, ScoreGatedDiracMixture


def edm_noise(t):
    return t


@pytest.fixture
def gate():
    return NoiseGate(type_gate="quadratic", nu=5.0)


@pytest.fixture
def sgdm(gate):
    means = torch.randn(4, 1, 3)   # (B=4, N=1, D=3)
    return ScoreGatedDiracMixture(means, gate, edm_noise)


class TestScoreSingleComponent:

    def test_matches_formula(self, gate, sgdm):
        x = torch.randn(4, 3)
        t = torch.rand(1)
        score = sgdm(x, t)
        noise = edm_noise(t)
        means_flat = sgdm.means.squeeze(1)
        expected = gate(noise) * (means_flat - x) / noise**2
        assert torch.allclose(score, expected, atol=1e-5)

    def test_direction_toward_mean(self, sgdm):
        x = torch.randn(4, 3)
        t = torch.rand(1)
        score = sgdm(x, t)
        direction = sgdm.means.squeeze(1) - x
        cos_sim = F.cosine_similarity(score.flatten(1), direction.flatten(1), dim=1)
        assert torch.all(torch.isclose(cos_sim, torch.tensor(1.0), atol=1e-5))


class TestUpdate:

    def test_returns_new_instance_with_new_means(self, sgdm):
        new_means = torch.randn_like(sgdm.means)
        updated = sgdm.update(new_means)
        assert updated is not sgdm
        assert torch.allclose(updated.means, new_means)
        assert not torch.allclose(sgdm.means, new_means)

    def test_preserves_noise_gate_and_noise(self, gate, sgdm):
        updated = sgdm.update(torch.randn_like(sgdm.means))
        assert updated.noise_gate is gate
        assert updated.noise is sgdm.noise

    def test_score_uses_new_means(self, gate, sgdm):
        new_means = torch.randn(4, 1, 3)
        updated = sgdm.update(new_means)
        x = torch.randn(4, 3)
        t = torch.rand(1)
        noise = edm_noise(t)
        score = updated(x, t)
        expected = gate(noise) * (new_means.squeeze(1) - x) / noise**2
        assert torch.allclose(score, expected, atol=1e-4)

    def test_forward_raises_when_means_none(self, gate):
        sgdm = ScoreGatedDiracMixture(None, gate, edm_noise)
        x = torch.randn(1, 1)
        with pytest.raises(RuntimeError, match="update"):
            sgdm(x, torch.tensor(1.0))


def _make_sgdm(gate, n_modes, channeled, **kwargs):
    """Helper to create SGDM with correct means shape for each variant."""
    if channeled:
        means = torch.randn(2, n_modes, 3, 8)   # (B, N, C, D)
    else:
        means = torch.randn(2, n_modes, 8)       # (B, N, D)
    return ScoreGatedDiracMixture(means, gate, edm_noise, channeled=channeled, **kwargs)


def _x_for(sgdm):
    """Return an x with the right shape for the given SGDM."""
    # means is (B, N, *data_shape); x is (B, *data_shape)
    return torch.randn(sgdm.means.shape[0], *sgdm.means.shape[2:])


class TestSharedScoreProperties:
    """Properties that hold for all three score variants."""

    @pytest.mark.parametrize("n_modes, channeled", [
        (1, False),
        (4, False),
        (4, True),
    ])
    def test_gate_zero_returns_zeros(self, gate, n_modes, channeled):
        sgdm = _make_sgdm(gate, n_modes, channeled)
        x = _x_for(sgdm)
        score = sgdm(x, torch.tensor(0.0))
        assert torch.all(score == 0.0)

    @pytest.mark.parametrize("n_modes, channeled", [
        (1, False),
        (4, False),
        (4, True),
    ])
    def test_score_zero_above_noise_onset(self, n_modes, channeled):
        gate = NoiseGate(type_gate="quadratic", nu=1.0, noise_onset=10.0)
        sgdm = _make_sgdm(gate, n_modes, channeled)
        x = _x_for(sgdm)
        score = sgdm(x, torch.tensor(15.0))
        assert torch.all(score == 0.0)

    @pytest.mark.parametrize("n_modes, channeled", [
        (1, False),
        (4, False),
        (4, True),
    ])
    def test_output_shape_matches_input(self, gate, n_modes, channeled):
        sgdm = _make_sgdm(gate, n_modes, channeled)
        x = _x_for(sgdm)
        score = sgdm(x, torch.tensor(10.0))
        assert score.shape == x.shape

    @pytest.mark.parametrize("n_modes, channeled", [
        (1, False),
        (4, False),
        (4, True),
    ])
    def test_should_eval_short_circuits(self, gate, n_modes, channeled):
        sgdm = _make_sgdm(gate, n_modes, channeled)

        def _score_raises(x, t):
            raise AssertionError("_score was called despite gate < 1e-4")

        sgdm._score = _score_raises
        x = _x_for(sgdm)
        result = sgdm(x, torch.tensor(0.0))
        assert torch.all(result == 0.0)


class TestScoreForMixture:

    def test_output_shape(self, gate):
        means = torch.randn(2, 4, 8)
        sgdm = ScoreGatedDiracMixture(means, gate, edm_noise)
        x = torch.randn(2, 8)
        score = sgdm(x, torch.tensor(10.0))
        assert score.shape == x.shape

    def test_matches_formula(self, gate):
        means = torch.randn(2, 3, 5)
        sgdm = ScoreGatedDiracMixture(means, gate, edm_noise)
        x = torch.randn(2, 5)
        t = torch.tensor(10.0)
        noise = edm_noise(t)

        score = sgdm(x, t)

        dif = means - x.unsqueeze(1)
        attn = sgdm.attention(dif)
        weights = attn * gate(noise)
        expected = torch.einsum("BN, BND -> BD", weights, dif) / noise**2
        assert torch.allclose(score, expected, atol=1e-5)

    def test_reduces_to_single_when_means_identical(self, gate):
        single_mean = torch.randn(2, 1, 5)
        means = single_mean.expand(2, 4, 5).clone()

        sgdm_single = ScoreGatedDiracMixture(single_mean, gate, edm_noise)
        sgdm_mixture = ScoreGatedDiracMixture(means, gate, edm_noise)

        x = torch.randn(2, 5)
        t = torch.tensor(10.0)
        assert torch.allclose(sgdm_single(x, t), sgdm_mixture(x, t), atol=1e-5)


class TestScoreForMixtureChanneled:

    def test_output_shape(self, gate):
        means = torch.randn(2, 3, 4, 8)  # (B, N, C, D)
        sgdm = ScoreGatedDiracMixture(means, gate, edm_noise, channeled=True)
        x = torch.randn(2, 4, 8)
        score = sgdm(x, torch.tensor(10.0))
        assert score.shape == x.shape

    def test_matches_formula(self, gate):
        from einops import rearrange
        means = torch.randn(2, 3, 4, 8)  # (B, N, C, D)
        sgdm = ScoreGatedDiracMixture(means, gate, edm_noise, channeled=True)
        x = torch.randn(2, 4, 8)
        t = torch.tensor(10.0)
        noise = edm_noise(t)

        score = sgdm(x, t)

        dif = means - x.unsqueeze(1)                                  # (B, N, C, D)
        dif_flat = rearrange(dif, "B N C ... -> B (N C) ...")
        attn = sgdm.attention(dif_flat)                               # (B, N*C)
        attn = rearrange(attn, "B (N C) -> B N C", N=3)              # (B, N, C)
        weights = attn * gate(noise)
        expected = torch.einsum("BNC, BNCD -> BCD", weights, dif) / noise**2
        assert torch.allclose(score, expected, atol=1e-5)


    def test_channeled_score_is_per_channel_rescaling(self, gate):
        """With N=1, score_c = gate(σ) * a_c * d_c / σ², with different a_c per channel."""
        from einops import rearrange
        means = torch.zeros(1, 1, 3, 8)       # (B=1, N=1, C=3, D=8)
        means[0, 0, 0, :] = 0.1               # channel 0: close to x=0
        means[0, 0, 1, :] = 1.0               # channel 1: moderate
        means[0, 0, 2, :] = 10.0              # channel 2: far

        sgdm = ScoreGatedDiracMixture(means, gate, edm_noise, channeled=True)
        x = torch.rand(1, 3, 8)
        t = torch.tensor(10.0)
        noise = edm_noise(t)

        score = sgdm(x, t)                    # (1, 3, 8)
        dif = means.squeeze(1) - x            # (1, 3, 8)

        # Get per-channel attention weights a_c
        dif_unsq = (means - x.unsqueeze(1))                       # (1, 1, 3, 8)
        dif_flat = rearrange(dif_unsq, "B N C ... -> B (N C) ...") # (1, 3, 8)
        attn = sgdm.attention(dif_flat)                            # (1, 3)
        attn = rearrange(attn, "B (N C) -> B N C", N=1)           # (1, 1, 3)

        # Verify score_c = gate(σ) * a_c * d_c / σ²
        expected = gate(noise) * attn.squeeze(1).unsqueeze(-1) * dif / noise**2  # (1, 3, 8)
        assert torch.allclose(score, expected, atol=1e-5)

        # a_c differ across channels
        assert not torch.allclose(attn[0, 0, 0], attn[0, 0, 2])


class TestScoreFunctionDispatch:
    """Verify _score is bound to the correct method based on n_modes and channeled."""

    @pytest.mark.parametrize("n_modes, channeled, expected_name", [
        (1, False, "_score_single_component"),
        (4, False, "_score_for_mixture"),
        (4, True,  "_score_for_mixture_channeled"),
    ])
    def test_dispatch(self, gate, n_modes, channeled, expected_name):
        if channeled:
            means = torch.randn(2, n_modes, 3, 8)  # (B, N, C, D)
        else:
            means = torch.randn(2, n_modes, 8)      # (B, N, D)
        sgdm = ScoreGatedDiracMixture(means, gate, edm_noise, channeled=channeled)
        assert sgdm._score.__name__ == expected_name


class TestMeansShapeConvention:
    """After update, means in the inner vf must have shape (B, N, *data_shape)."""

    @pytest.mark.parametrize("data_shape", [(3,), (3, 8, 8)])
    def test_update_without_mode_dim_adds_it(self, gate, data_shape):
        """Passing (B, *data_shape) with means_has_mode_dim=False → means become (B, 1, *data_shape)."""
        examples = torch.randn(2, *data_shape)
        sgdm = ScoreGatedDiracMixture(examples, gate, edm_noise, means_has_mode_dim=False)
        assert sgdm.means.shape == (2, 1, *data_shape)

    @pytest.mark.parametrize("data_shape", [(3,), (3, 8, 8)])
    def test_update_with_mode_dim_preserves_it(self, gate, data_shape):
        """Passing (B, N, *data_shape) with means_has_mode_dim=True → means kept as-is."""
        examples = torch.randn(2, 4, *data_shape)
        sgdm = ScoreGatedDiracMixture(examples, gate, edm_noise, means_has_mode_dim=True)
        assert sgdm.means.shape == (2, 4, *data_shape)

    @pytest.mark.parametrize("data_shape", [(3,), (3, 8, 8)])
    def test_default_does_not_alter_means_shape(self, gate, data_shape):
        """By default (means_has_mode_dim=True), so means shape are unaltered"""
        means = torch.randn(2, 1, *data_shape)
        sgdm = ScoreGatedDiracMixture(means, gate, edm_noise)
        assert sgdm.means.shape == (2, 1, *data_shape)

    @pytest.mark.parametrize("data_shape", [(3,), (4, 8, 8)])
    def test_ppg_update_means_shape(self, data_shape):
        """PushPullVF.update passes examples without mode dim; inner vf should add it."""
        from ppg import create_sgdm, create_ppg_linear, EasyDictNested

        sgdm = create_sgdm(type_gate="quadratic", nu=5.0)
        ppg = create_ppg_linear(vf_inner=sgdm)

        examples = torch.randn(2, *data_shape)
        state = EasyDictNested(examples=examples)
        ppg.update(state)

        assert ppg.vf_inner.means.shape == (2, 1, *data_shape)
        assert ppg.vf_inner.n_modes == 1
