import pytest
import torch
from ppg import AmbientLatentMap, ChannelSelectMap, FlattenMap, MatrixLatentMap, RandomLinearLatentMap, CoordinateSelectMap


class TestAmbientLatentMap:

    @pytest.mark.parametrize("shape", [(4, 3), (2, 3, 8, 8)])
    def test_forward_is_identity(self, shape):
        m = AmbientLatentMap()
        x = torch.randn(shape)
        z = m(x)
        assert z is x

    @pytest.mark.parametrize("shape", [(4, 3), (2, 3, 8, 8)])
    def test_inv_is_identity(self, shape):
        m = AmbientLatentMap()
        z = torch.randn(shape)
        x = m.inv(z)
        assert x is z


class TestMatrixLatentMap:

    def test_round_trip_full_rank(self):
        """When dim_out >= dim_in, inv(forward(x)) ≈ x."""
        mat = torch.randn(8, 4)  # (L=8, D=4), full row-rank
        m = MatrixLatentMap(mat)
        x = torch.randn(2, 4)
        x_rec = m.inv(m(x))
        assert torch.allclose(x_rec, x, atol=1e-5)

    def test_round_trip_is_projection(self):
        """When dim_out < dim_in, inv(forward(x)) == pinv(A) @ A @ x."""
        mat = torch.randn(3, 8)  # (L=3, D=8), rank-deficient
        mat_inv = torch.linalg.pinv(mat)
        m = MatrixLatentMap(mat)
        x = torch.randn(2, 8)
        x_rec = m.inv(m(x))
        # pinv(A) @ A @ x is the projection
        proj = torch.einsum("dl, le, ...e -> ...d", mat_inv, mat, x)
        assert torch.allclose(x_rec, proj, atol=1e-5)

    def test_forward_shape_unchanneled(self):
        mat = torch.randn(6, 4)
        m = MatrixLatentMap(mat)
        x = torch.randn(2, 4)
        assert m(x).shape == (2, 6)

    def test_inv_shape_unchanneled(self):
        mat = torch.randn(6, 4)
        m = MatrixLatentMap(mat)
        z = torch.randn(2, 6)
        assert m.inv(z).shape == (2, 4)

    def test_forward_shape_channeled(self):
        mat = torch.randn(5, 6, 4)  # (C=5, L=6, D=4)
        m = MatrixLatentMap(mat)
        x = torch.randn(2, 4)
        assert m(x).shape == (2, 5, 6)

    def test_inv_shape_channeled(self):
        mat = torch.randn(5, 6, 4)
        m = MatrixLatentMap(mat)
        z = torch.randn(2, 5, 6)
        assert m.inv(z).shape == (2, 4)

    def test_pinv_auto_computed(self):
        mat = torch.randn(6, 4)
        m = MatrixLatentMap(mat)
        expected_inv = torch.linalg.pinv(mat)
        assert torch.allclose(m.mat_inv, expected_inv, atol=1e-5)

    @pytest.mark.parametrize("ndim", [1, 4])
    def test_invalid_mat_rank_raises(self, ndim):
        shapes = {1: (4,), 4: (2, 3, 4, 5)}
        mat = torch.randn(shapes[ndim])
        with pytest.raises(ValueError):
            MatrixLatentMap(mat)

    def test_is_channeled_flag(self):
        m_unch = MatrixLatentMap(torch.randn(6, 4))
        assert m_unch.is_channeled == False
        assert m_unch._forward == m_unch._forward_unchanneled
        assert m_unch._inv == m_unch._inv_unchanneled

        m_ch = MatrixLatentMap(torch.randn(3, 6, 4))
        assert m_ch.is_channeled == True
        assert m_ch._forward == m_ch._forward_channeled
        assert m_ch._inv == m_ch._inv_channeled

    def test_projection_is_idempotent(self):
        """inv(forward(inv(forward(x)))) == inv(forward(x))."""
        mat = torch.randn(3, 8)  # rank-deficient
        m = MatrixLatentMap(mat)
        x = torch.randn(2, 8)
        once = m.inv(m(x))
        twice = m.inv(m(once))
        assert torch.allclose(once, twice, atol=1e-5)


# ---------------------------------------------------------------------------
# Shared parametrized tests: MatrixLatentMap and RandomLinearLatentMap
# ---------------------------------------------------------------------------

@pytest.fixture(params=["matrix", "random_linear"])
def unchanneled_map(request):
    if request.param == "matrix":
        return MatrixLatentMap(torch.randn(8, 4))
    else:
        m = RandomLinearLatentMap(seed=42, dim_in=4, dim_out=8)
        return m.matrix_map


@pytest.fixture(params=["matrix", "random_linear"])
def channeled_map(request):
    if request.param == "matrix":
        return MatrixLatentMap(torch.randn(5, 6, 4))
    else:
        m = RandomLinearLatentMap(seed=42, dim_in=4, dim_out=6, n_features=5)
        return m.matrix_map


class TestSharedLinearMapBehavior:

    def test_round_trip_full_rank(self, unchanneled_map):
        x = torch.randn(2, 4)
        x_rec = unchanneled_map.inv(unchanneled_map(x))
        assert torch.allclose(x_rec, x, atol=1e-5)

    def test_forward_shape_unchanneled(self, unchanneled_map):
        x = torch.randn(2, 4)
        assert unchanneled_map(x).shape == (2, 8)

    def test_inv_shape_unchanneled(self, unchanneled_map):
        z = torch.randn(2, 8)
        assert unchanneled_map.inv(z).shape == (2, 4)

    def test_forward_shape_channeled(self, channeled_map):
        x = torch.randn(2, 4)
        assert channeled_map(x).shape == (2, 5, 6)

    def test_inv_shape_channeled(self, channeled_map):
        z = torch.randn(2, 5, 6)
        assert channeled_map.inv(z).shape == (2, 4)

    def test_projection_is_idempotent(self, unchanneled_map):
        x = torch.randn(2, 4)
        once = unchanneled_map.inv(unchanneled_map(x))
        twice = unchanneled_map.inv(unchanneled_map(once))
        assert torch.allclose(once, twice, atol=1e-5)


# ---------------------------------------------------------------------------
# RandomLinearLatentMap-specific tests
# ---------------------------------------------------------------------------

class TestRandomLinearLatentMap:

    def test_deterministic_given_same_seed(self):
        m1 = RandomLinearLatentMap(seed=123, dim_in=4, dim_out=8)
        m2 = RandomLinearLatentMap(seed=123, dim_in=4, dim_out=8)
        assert torch.equal(m1.matrix_map.mat, m2.matrix_map.mat)

    def test_different_seeds_produce_different_matrices(self):
        m1 = RandomLinearLatentMap(seed=1, dim_in=4, dim_out=8)
        m2 = RandomLinearLatentMap(seed=2, dim_in=4, dim_out=8)
        assert not torch.equal(m1.matrix_map.mat, m2.matrix_map.mat)

    def test_n_features_produces_channeled_map(self):
        m = RandomLinearLatentMap(seed=42, dim_in=4, dim_out=6, n_features=5)
        assert m.is_channeled is True
        assert m.matrix_map.mat.shape == (5, 6, 4)

    def test_no_n_features_produces_unchanneled_map(self):
        m = RandomLinearLatentMap(seed=42, dim_in=4, dim_out=8)
        assert m.is_channeled is False
        assert m.matrix_map.mat.ndim == 2


class TestChannelSelectMap:

    @pytest.mark.parametrize("idx, C", [(0, 4), (2, 4), (3, 4)])
    def test_forward_selects_right_channel(self, idx, C):
        m = ChannelSelectMap(idx=idx)
        x = torch.randn(2, C, 8, 8)
        z = m(x)
        assert z.shape == (2, 1, 8, 8)
        assert torch.equal(z, x[:, idx].unsqueeze(1))

    @pytest.mark.parametrize("idx", [0, 1, 3])
    def test_round_trip(self, idx):
        m = ChannelSelectMap(idx=idx)
        x = torch.randn(2, 4, 8, 8)
        x_rec = m.inv(m(x))
        assert torch.equal(x_rec, x)

    def test_inv_before_forward_raises(self):
        m = ChannelSelectMap(idx=0)
        z = torch.randn(2, 1, 8, 8)
        with pytest.raises(RuntimeError):
            m.inv(z)

    def test_complement_shape(self):
        m = ChannelSelectMap(idx=1)
        x = torch.randn(2, 4, 8, 8)
        m(x)
        assert m._complement.shape == (2, 3, 8, 8)

    def test_channel_ordering_preserved(self):
        m = ChannelSelectMap(idx=2)
        # Each channel is a distinct constant
        x = torch.zeros(1, 4, 3, 3)
        for c in range(4):
            x[:, c] = float(c)
        x_rec = m.inv(m(x))
        for c in range(4):
            assert torch.all(x_rec[:, c] == float(c))


class TestFlattenMap:

    def test_forward_shape(self):
        """(B, C, H, W) -> (B, C*H*W)"""
        m = FlattenMap()
        x = torch.randn(2, 3, 8, 8)
        z = m(x)
        assert z.shape == (2, 3 * 8 * 8)

    def test_round_trip(self):
        """inv(forward(x)) recovers original tensor and shape."""
        m = FlattenMap()
        x = torch.randn(2, 3, 8, 8)
        z = m(x)
        x_rec = m.inv(z)
        assert torch.equal(x_rec, x)

    def test_data_dim_less_than_1_raises(self):
        with pytest.raises(RuntimeError):
            FlattenMap(data_dim=0)

    def test_inv_before_forward_raises(self):
        m = FlattenMap()
        z = torch.randn(2, 10)
        with pytest.raises(TypeError):
            m.inv(z)

    def test_data_dim_greater_than_1(self):
        """With data_dim=2, (B, C, H, W) -> (B, C, H*W)."""
        m = FlattenMap(data_dim=2)
        x = torch.randn(2, 3, 4, 5)
        z = m(x)
        assert z.shape == (2, 3, 4 * 5)
        x_rec = m.inv(z)
        assert torch.equal(x_rec, x)


class TestCoordinateSelectMap:

    @pytest.mark.parametrize("indices", [[0, 2], [1], [0, 1, 2]])
    def test_forward_selects_correct_elements(self, indices):
        m = CoordinateSelectMap(indices)
        x = torch.randn(2, 5)
        z = m(x)
        assert z.shape == (2, len(indices))
        assert torch.equal(z, x[:, indices])

    @pytest.mark.parametrize("shape", [(5,), (2, 5), (2, 3, 4, 5)])
    def test_forward_across_shapes(self, shape):
        m = CoordinateSelectMap([0, 2])
        x = torch.randn(*shape)
        z = m(x)
        assert z.shape == (*shape[:-1], 2)
        assert torch.equal(z, x[..., [0, 2]])

    def test_inv_before_forward_raises_without_D(self):
        m = CoordinateSelectMap([0, 1])
        with pytest.raises(RuntimeError):
            m.inv(torch.randn(2, 2))

    def test_inv_works_without_forward_when_D_provided(self):
        m = CoordinateSelectMap([0, 2], D=5)
        z = torch.randn(2, 2)
        out = m.inv(z)
        assert out.shape == (2, 5)

    def test_D_inferred_from_forward(self):
        m = CoordinateSelectMap([0, 2])
        x = torch.randn(2, 5)
        m(x)
        assert m.D == 5

    def test_projection_is_idempotent(self):
        """inv(forward(inv(forward(x)))) == inv(forward(x)) — true projection."""
        m = CoordinateSelectMap([0, 2])
        x = torch.randn(2, 5)
        once = m.inv(m(x))
        twice = m.inv(m(once))
        assert torch.equal(once, twice)

    def test_selected_indices_preserved_in_projection(self):
        """inv(forward(x)) keeps selected coordinates, zeros the rest."""
        m = CoordinateSelectMap([0, 2])
        x = torch.randn(2, 5)
        proj = m.inv(m(x))
        assert torch.equal(proj[..., [0, 2]], x[..., [0, 2]])
        assert torch.equal(proj[..., [1, 3, 4]], torch.zeros(2, 3))

    def test_non_sorted_indices_ordering_preserved(self):
        m = CoordinateSelectMap([3, 1], D=5)
        x = torch.randn(2, 5)
        z = m(x)
        assert torch.equal(z[:, 0], x[:, 3])
        assert torch.equal(z[:, 1], x[:, 1])

    def test_full_index_selection_is_identity(self):
        D = 5
        m = CoordinateSelectMap(list(range(D)))
        x = torch.randn(2, D)
        assert torch.equal(m(x), x)
        assert torch.equal(m.inv(m(x)), x)
