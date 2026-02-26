import pytest
import torch

from fast_td3.fast_td3_utils import EmpiricalNormalization


class TestEmpiricalNormalization:
    @pytest.fixture
    def norm(self):
        return EmpiricalNormalization(shape=5, device="cpu")

    def test_output_shape(self, norm):
        x = torch.randn(8, 5)
        out = norm(x)
        assert out.shape == (8, 5)

    def test_initial_state(self, norm):
        assert torch.allclose(norm._mean, torch.zeros(1, 5))
        assert torch.allclose(norm._var, torch.ones(1, 5))
        assert norm.count.item() == 0

    def test_updates_statistics_in_training(self, norm):
        norm.train()
        x = torch.randn(1000, 5) * 3.0 + 2.0
        norm(x)
        assert norm.count.item() == 1000
        assert torch.allclose(norm._mean, torch.full((1, 5), 2.0), atol=0.5)

    def test_no_update_in_eval(self, norm):
        norm.eval()
        x = torch.randn(100, 5) * 3.0 + 2.0
        norm(x)
        assert norm.count.item() == 0
        assert torch.allclose(norm._mean, torch.zeros(1, 5))

    def test_convergence_over_batches(self):
        norm = EmpiricalNormalization(shape=3, device="cpu")
        norm.train()
        mean = torch.tensor([1.0, -2.0, 3.0])
        std = torch.tensor([0.5, 1.0, 2.0])
        for _ in range(100):
            x = torch.randn(64, 3) * std + mean
            norm(x)
        assert torch.allclose(norm._mean.squeeze(), mean, atol=0.1)
        assert torch.allclose(norm._std.squeeze(), std, atol=0.2)

    def test_normalized_output_approximately_standard(self):
        norm = EmpiricalNormalization(shape=3, device="cpu")
        norm.train()
        for _ in range(50):
            x = torch.randn(128, 3) * 5.0 + 10.0
            norm(x)
        x = torch.randn(1000, 3) * 5.0 + 10.0
        norm.eval()
        out = norm(x)
        assert torch.allclose(out.mean(dim=0), torch.zeros(3), atol=0.3)
        assert torch.allclose(out.std(dim=0), torch.ones(3), atol=0.3)

    def test_inverse(self, norm):
        norm.train()
        x = torch.randn(100, 5) * 2.0 + 1.0
        normalized = norm(x)
        recovered = norm.inverse(normalized)
        assert torch.allclose(x, recovered, atol=1e-4)

    def test_no_center_mode(self, norm):
        norm.train()
        x = torch.randn(100, 5) * 2.0 + 1.0
        out_center = norm(x, center=True)
        norm.eval()
        out_no_center = norm(x, center=False)
        assert not torch.allclose(out_center, out_no_center)

    def test_shape_mismatch_raises(self, norm):
        with pytest.raises(ValueError):
            norm(torch.randn(8, 3))

    def test_mean_std_properties(self, norm):
        norm.train()
        x = torch.randn(50, 5)
        norm(x)
        assert norm.mean.shape == (5,)
        assert norm.std.shape == (5,)
