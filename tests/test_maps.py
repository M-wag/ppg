import pytest
import torch
from ppg import AmbientLatentMap, FlattenMap, MatrixLatentMap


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
        x = torch.randn(2, 1, 4)
        x_rec = m.inv(m(x))
        assert torch.allclose(x_rec, x, atol=1e-5)

    def test_round_trip_is_projection(self):
        """When dim_out < dim_in, inv(forward(x)) == pinv(A) @ A @ x."""
        mat = torch.randn(3, 8)  # (L=3, D=8), rank-deficient
        mat_inv = torch.linalg.pinv(mat)
        m = MatrixLatentMap(mat)
        x = torch.randn(2, 1, 8)
        x_rec = m.inv(m(x))
        # pinv(A) @ A @ x is the projection
        proj = torch.einsum("dl, le, bne -> bnd", mat_inv, mat, x)
        assert torch.allclose(x_rec, proj, atol=1e-5)

    def test_forward_shape_unchanneled(self):
        mat = torch.randn(6, 4)
        m = MatrixLatentMap(mat)
        x = torch.randn(2, 3, 4)
        assert m(x).shape == (2, 3, 6)

    def test_inv_shape_unchanneled(self):
        mat = torch.randn(6, 4)
        m = MatrixLatentMap(mat)
        z = torch.randn(2, 3, 6)
        assert m.inv(z).shape == (2, 3, 4)

    def test_forward_shape_channeled(self):
        mat = torch.randn(5, 6, 4)  # (C=5, L=6, D=4)
        m = MatrixLatentMap(mat)
        x = torch.randn(2, 3, 4)
        assert m(x).shape == (2, 3, 5, 6)

    def test_inv_shape_channeled(self):
        mat = torch.randn(5, 6, 4)
        m = MatrixLatentMap(mat)
        z = torch.randn(2, 3, 5, 6)
        assert m.inv(z).shape == (2, 3, 4)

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
        x = torch.randn(2, 1, 8)
        once = m.inv(m(x))
        twice = m.inv(m(once))
        assert torch.allclose(once, twice, atol=1e-5)


class TestFlattenMap:

    def test_forward_shape(self):
        """(B, N, C, H, W) -> (B, N, C*H*W)"""
        m = FlattenMap()
        x = torch.randn(2, 1, 3, 8, 8)
        z = m(x)
        assert z.shape == (2, 1, 3 * 8 * 8)

    def test_round_trip(self):
        """inv(forward(x)) recovers original tensor and shape."""
        m = FlattenMap()
        x = torch.randn(2, 1, 3, 8, 8)
        z = m(x)
        x_rec = m.inv(z)
        assert torch.equal(x_rec, x)

    def test_data_dim_less_than_2_raises(self):
        with pytest.raises(RuntimeError):
            FlattenMap(data_dim=1)

    def test_inv_before_forward_raises(self):
        m = FlattenMap()
        z = torch.randn(2, 1, 10)
        with pytest.raises(TypeError):
            m.inv(z)

    def test_data_dim_greater_than_2(self):
        """With data_dim=3, (B, N, C, H, W) -> (B, N, C, H*W)."""
        m = FlattenMap(data_dim=3)
        x = torch.randn(2, 1, 3, 4, 5)
        z = m(x)
        assert z.shape == (2, 1, 3, 4 * 5)
        x_rec = m.inv(z)
        assert torch.equal(x_rec, x)
