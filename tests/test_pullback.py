import pytest
import torch
from ppg import PullbackLinear, PullbackNumericalDifferentiation, PullbackJVP

# Fixed map used across tests: g: R^L -> R^D, g(z) = A @ z
L, D = 4, 6
A = torch.randn(D, L)


def linear_inv(z, noise=None):
    return A @ z


def nonlinear_inv(z, noise=None):
    # g(z) = exp(z), exact JVP is exp(z) * dz (elementwise, so L == D)
    return torch.exp(z)


# ---------------------------------------------------------------------------
# PullbackLinear
# ---------------------------------------------------------------------------

class TestPullbackLinear:

    @pytest.fixture
    def pb(self):
        return PullbackLinear()

    def test_applies_latent_inv_to_dz(self, pb):
        z = torch.randn(L)
        dz = torch.randn(L)
        noise = torch.tensor(1.0)

        result = pb(linear_inv, z, dz, noise)
        expected = A @ dz

        assert torch.allclose(result, expected, atol=1e-5)

    def test_z_is_ignored(self, pb):
        dz = torch.randn(L)
        noise = torch.tensor(1.0)

        result1 = pb(linear_inv, torch.randn(L), dz, noise)
        result2 = pb(linear_inv, torch.randn(L), dz, noise)

        assert torch.allclose(result1, result2)


# ---------------------------------------------------------------------------
# PullbackNumericalDifferentiation
# ---------------------------------------------------------------------------

class TestPullbackNumericalDifferentiation:

    def test_step_size_formula(self):
        slope, intercept = 2.0, 0.5
        pb = PullbackNumericalDifferentiation(step_size_slope=slope, step_size_intercept=intercept)

        for noise_val in [0.0, 1.0, 3.0, 10.0]:
            noise = torch.tensor(noise_val)
            expected = torch.tensor(noise_val**2 * slope + intercept)
            assert torch.isclose(pb.step_size(noise), expected)

    def test_correctness_on_linear_function(self):
        # Linear maps have zero higher-order terms so finite difference is exact
        pb = PullbackNumericalDifferentiation(step_size_slope=0.0, step_size_intercept=1e-3)
        z = torch.randn(L)
        dz = torch.randn(L)

        result = pb(linear_inv, z, dz, torch.tensor(0.0))
        expected = A @ dz

        assert torch.allclose(result, expected, atol=1e-3) # Large tolerance allowed

# ---------------------------------------------------------------------------
# PullbackJVP
# ---------------------------------------------------------------------------

class TestPullbackJVP:

    @pytest.fixture
    def pb(self):
        return PullbackJVP()

    def test_correctness_on_linear_function(self, pb):
        z = torch.randn(L)
        dz = torch.randn(L)

        result = pb(linear_inv, z, dz, torch.tensor(1.0))
        expected = A @ dz

        assert torch.allclose(result, expected, atol=1e-5)

    def test_agrees_with_numdiff_on_nonlinear(self, pb):
        z = torch.randn(L) * 0.1
        dz = torch.randn(L)
        noise = torch.tensor(0.0)

        jvp_result = pb(nonlinear_inv, z, dz, noise)

        pb_nd = PullbackNumericalDifferentiation(step_size_slope=0.0, step_size_intercept=1e-5)
        nd_result = pb_nd(nonlinear_inv, z, dz, noise)

        assert torch.allclose(jvp_result, nd_result, atol=1e-2) # Very large tolerance allowed


# ---------------------------------------------------------------------------
# All pullbacks - no gradient tracking
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pb", [
    PullbackLinear(),
    PullbackNumericalDifferentiation(step_size_slope=0.0, step_size_intercept=1e-3),
    PullbackJVP(),
])
def test_no_gradient_tracking(pb):
    z = torch.randn(L)
    dz = torch.randn(L)

    result = pb(linear_inv, z, dz, torch.tensor(1.0))

    assert not result.requires_grad
