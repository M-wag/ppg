import pytest
import torch
from ppg import NoiseGate


# ---------------------------------------------------------------------------
# Quadratic gate: noise² / (noise² + nu²)
# ---------------------------------------------------------------------------

class TestQuadraticGate:

    @pytest.fixture
    def gate(self):
        return NoiseGate(type_gate="quadratic", nu=5.0)

    def test_zero_at_zero_noise(self, gate):
        # 0² / (0² + 25) = 0
        assert gate(0.0) == 0.0

    def test_half_at_nu(self, gate):
        # nu² / (nu² + nu²) = 0.5
        assert torch.isclose(gate(5.0), torch.tensor(0.5))

    def test_approaches_one_at_large_noise(self, gate):
        assert gate(5000.0) > 0.9999

    def test_monotonically_increasing(self, gate):
        noise_vals = torch.linspace(0.1, 100.0, 50)
        outputs = torch.stack([gate(n) for n in noise_vals])
        diffs = outputs[1:] - outputs[:-1]
        assert torch.all(diffs >= 0)


# ---------------------------------------------------------------------------
# Heaviside gate: 0 below nu, 1 at and above nu
# ---------------------------------------------------------------------------

class TestHeavisideGate:

    @pytest.fixture
    def gate(self):
        return NoiseGate(type_gate="heaviside", nu=5.0)

    def test_zero_below_nu(self, gate):
        assert gate(4.9) == 0.0

    def test_one_at_nu(self, gate):
        assert gate(5.0) == 1.0

    def test_one_above_nu(self, gate):
        assert gate(10.0) == 1.0


# ---------------------------------------------------------------------------
# noise_onset: hard cutoff — output is 0 when noise > noise_onset
# ---------------------------------------------------------------------------

class TestNoiseOnset:

    @pytest.mark.parametrize("type_gate", ["quadratic", "heaviside"])
    def test_zero_above_onset(self, type_gate):
        gate = NoiseGate(type_gate=type_gate, nu=5.0, noise_onset=10.0)
        assert gate(15.0) == 0.0

    @pytest.mark.parametrize("type_gate", ["quadratic", "heaviside"])
    def test_nonzero_below_onset(self, type_gate):
        # nu=1 so noise=50 is well above nu but below onset=100
        gate = NoiseGate(type_gate=type_gate, nu=1.0, noise_onset=100.0)
        assert gate(50.0) > 0.0


# ---------------------------------------------------------------------------
# Miscellaneous
# ---------------------------------------------------------------------------

def test_invalid_gate_type_raises():
    with pytest.raises(ValueError):
        NoiseGate(type_gate="unknown", nu=5.0)


@pytest.mark.parametrize("type_gate", ["quadratic", "heaviside"])
def test_output_shape_matches_input(type_gate):
    gate = NoiseGate(type_gate=type_gate, nu=5.0)
    noise = torch.tensor(3.0)
    assert gate(noise).shape == noise.shape
