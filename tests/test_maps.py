import pytest
import torch
from ppg import AmbientLatentMap, FlattenMap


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
