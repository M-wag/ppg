import pytest
import torch
from ppg import NoiseGate


TYPE_GATES = ["quadratic", "heaviside", "hill"]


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
# Hill gate: noise^n / (noise^n + nu^n), default n=3
# ---------------------------------------------------------------------------

class TestHillGate:

    @pytest.fixture
    def gate(self):
        return NoiseGate(type_gate="hill", nu=5.0)

    def test_zero_at_zero_noise(self, gate):
        assert gate(0.0) == 0.0

    def test_half_at_nu(self, gate):
        # nu^n / (nu^n + nu^n) = 0.5
        assert torch.isclose(gate(5.0), torch.tensor(0.5))

    def test_approaches_one_at_large_noise(self, gate):
        assert gate(5000.0) > 0.9999

    def test_monotonically_increasing(self, gate):
        noise_vals = torch.linspace(0.1, 100.0, 50)
        outputs = torch.stack([gate(n) for n in noise_vals])
        diffs = outputs[1:] - outputs[:-1]
        assert torch.all(diffs >= 0)

    def test_n2_matches_quadratic(self):
        hill = NoiseGate(type_gate="hill", nu=5.0, n=2)
        quad = NoiseGate(type_gate="quadratic", nu=5.0)
        for t in [0.0, 1.0, 5.0, 20.0, 100.0]:
            assert torch.isclose(hill(t), quad(t))

    def test_default_n_is_3(self, gate):
        assert gate.n == 3

    def test_steeper_with_higher_n(self):
        gate_low = NoiseGate(type_gate="hill", nu=5.0, n=3)
        gate_high = NoiseGate(type_gate="hill", nu=5.0, n=10)
        # Below nu, higher n gives smaller output (steeper transition)
        assert gate_high(3.0) < gate_low(3.0)
        # Above nu, higher n gives larger output
        assert gate_high(7.0) > gate_low(7.0)

    def test_n_inf_matches_heaviside(self):
        # n -> inf makes the hill gate converge to the heaviside step
        hill = NoiseGate(type_gate="hill", nu=5.0, n=float("inf"))
        heaviside = NoiseGate(type_gate="heaviside", nu=5.0)
        for t in [0.0, 1.0, 4.9, 5.0, 10.0, 100.0]:
            assert torch.equal(hill(t), heaviside(t))


# ---------------------------------------------------------------------------
# noise_onset: hard cutoff — output is 0 when noise > noise_onset
# ---------------------------------------------------------------------------

class TestNoiseOnset:

    @pytest.mark.parametrize("type_gate", TYPE_GATES)
    def test_zero_above_onset(self, type_gate):
        gate = NoiseGate(type_gate=type_gate, nu=5.0, noise_onset=10.0)
        assert gate(15.0) == 0.0

    @pytest.mark.parametrize("type_gate", TYPE_GATES)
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


@pytest.mark.parametrize("type_gate", TYPE_GATES)
def test_output_shape_matches_input(type_gate):
    gate = NoiseGate(type_gate=type_gate, nu=5.0)
    noise = torch.tensor(3.0)
    assert gate(noise).shape == noise.shape
