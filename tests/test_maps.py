import pytest
import torch
from ppg import AmbientLatentMap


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
