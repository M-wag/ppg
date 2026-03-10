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


# ---------------------------------------------------------------------------
# Single-component output matches analytical formula
# ---------------------------------------------------------------------------

def test_single_component_matches_formula(gate, sgdm):
    x = torch.randn(4, 3)
    t = torch.rand(1)   

    score = sgdm(x, t)

    noise = edm_noise(t)
    means_flat = sgdm.means.squeeze(1)
    expected = gate(noise) * (means_flat - x) / noise**2

    assert torch.allclose(score, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# Gate ≈ 0 at t=0 → forward returns zeros
# ---------------------------------------------------------------------------

def test_gate_zero_returns_zeros(sgdm):
    x = torch.randn(4, 3)
    score = sgdm(x, torch.tensor(0.0))   # gate(0) = 0 for quadratic
    assert torch.all(score == 0.0)


# ---------------------------------------------------------------------------
# Score points from x toward mean (cosine similarity = 1)
# ---------------------------------------------------------------------------

def test_score_direction_toward_mean(sgdm):
    x = torch.randn(4, 3)
    t = torch.rand(1)

    score = sgdm(x, t)
    direction = sgdm.means.squeeze(1) - x

    cos_sim = F.cosine_similarity(score.flatten(1), direction.flatten(1), dim=1)
    assert torch.all(torch.isclose(cos_sim, torch.tensor(1.0), atol=1e-5))


# ---------------------------------------------------------------------------
# Score is zero above noise_onset
# ---------------------------------------------------------------------------

def test_score_zero_above_noise_onset():
    means = torch.randn(4, 1, 3)
    gate = NoiseGate(type_gate="quadratic", nu=1.0, noise_onset=10.0)
    sgdm = ScoreGatedDiracMixture(means, gate, edm_noise)

    score = sgdm(torch.randn(4, 3), torch.tensor(15.0))
    assert torch.all(score == 0.0)


# ---------------------------------------------------------------------------
# Output shape matches input shape
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("data_shape", [(3,), (3, 8, 8)])
def test_output_shape_matches_input(gate, data_shape):
    means = torch.randn(4, 1, *data_shape)
    sgdm = ScoreGatedDiracMixture(means, gate, edm_noise)

    x = torch.randn(4, *data_shape)
    score = sgdm(x, torch.tensor(10.0))
    assert score.shape == x.shape


# ---------------------------------------------------------------------------
# should_eval short-circuits: _score never called when gate < 1e-4
# ---------------------------------------------------------------------------

def test_should_eval_short_circuits(sgdm):
    def _score_raises(x, t):
        raise AssertionError("_score was called despite gate < 1e-4")

    sgdm._score = _score_raises
    result = sgdm(torch.randn(4, 3), torch.tensor(0.0))
    assert torch.all(result == 0.0)


# ---------------------------------------------------------------------------
# update
# ---------------------------------------------------------------------------

def test_update_returns_new_instance_with_new_means(sgdm):
    new_means = torch.randn_like(sgdm.means)
    updated = sgdm.update(new_means)

    assert updated is not sgdm
    assert torch.allclose(updated.means, new_means)
    assert not torch.allclose(sgdm.means, new_means)


def test_update_preserves_noise_gate_and_noise(gate, sgdm):
    updated = sgdm.update(torch.randn_like(sgdm.means))

    assert updated.noise_gate is gate
    assert updated.noise is sgdm.noise


def test_update_score_uses_new_means(gate, sgdm):
    new_means = torch.randn(4, 1, 3)
    updated = sgdm.update(new_means)

    x = torch.randn(4, 3)
    t = torch.rand(1)
    noise = edm_noise(t)

    score = updated(x, t)
    expected = gate(noise) * (new_means.squeeze(1) - x) / noise**2

    assert torch.allclose(score, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# Forward raises RuntimeError when means=None (uninitialized)
# ---------------------------------------------------------------------------

def test_forward_raises_when_means_none(gate):
    sgdm = ScoreGatedDiracMixture(None, gate, edm_noise)
    x = torch.randn(1, 1)
    with pytest.raises(RuntimeError, match="update"):
        sgdm(x, torch.tensor(1.0))


# ---------------------------------------------------------------------------
# Means shape convention: always (B, N, *data_shape)
# ---------------------------------------------------------------------------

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
        from ppg import create_sgdm, create_ppg, EasyDictNested

        sgdm = create_sgdm(type_gate="quadratic", nu=5.0)
        ppg = create_ppg(vf_inner=sgdm)

        examples = torch.randn(2, *data_shape)
        state = EasyDictNested(examples=examples)
        ppg.update(state)

        assert ppg.vf_inner.means.shape == (2, 1, *data_shape)
        assert ppg.vf_inner.n_modes == 1
