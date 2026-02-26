import pytest
import torch

from fast_td3.fast_td3 import Critic, DistributionalQNetwork


class TestDistributionalQNetwork:
    @pytest.fixture
    def qnet(self):
        return DistributionalQNetwork(
            n_obs=10,
            n_act=4,
            num_atoms=51,
            v_min=-10.0,
            v_max=10.0,
            hidden_dim=64,
            device="cpu",
        )

    def test_forward_output_shape(self, qnet):
        obs = torch.randn(8, 10)
        actions = torch.randn(8, 4)
        out = qnet(obs, actions)
        assert out.shape == (8, 51)

    def test_projection_output_shape(self, qnet):
        obs = torch.randn(8, 10)
        actions = torch.randn(8, 4)
        rewards = torch.randn(8)
        bootstrap = torch.ones(8)
        q_support = torch.linspace(-10.0, 10.0, 51)
        proj = qnet.projection(obs, actions, rewards, bootstrap, 0.99, q_support, "cpu")
        assert proj.shape == (8, 51)

    def test_projection_is_valid_distribution(self, qnet):
        obs = torch.randn(8, 10)
        actions = torch.randn(8, 4)
        rewards = torch.randn(8)
        bootstrap = torch.ones(8)
        q_support = torch.linspace(-10.0, 10.0, 51)
        proj = qnet.projection(obs, actions, rewards, bootstrap, 0.99, q_support, "cpu")
        sums = proj.sum(dim=1)
        assert torch.allclose(sums, torch.ones(8), atol=1e-5)
        assert (proj >= 0).all()


class TestCritic:
    @pytest.fixture
    def critic(self):
        return Critic(
            n_obs=10,
            n_act=4,
            num_atoms=51,
            v_min=-10.0,
            v_max=10.0,
            hidden_dim=64,
            device="cpu",
        )

    def test_forward_returns_two_heads(self, critic):
        obs = torch.randn(8, 10)
        actions = torch.randn(8, 4)
        q1, q2 = critic(obs, actions)
        assert q1.shape == (8, 51)
        assert q2.shape == (8, 51)

    def test_two_heads_differ(self, critic):
        obs = torch.randn(8, 10)
        actions = torch.randn(8, 4)
        q1, q2 = critic(obs, actions)
        assert not torch.allclose(q1, q2)

    def test_projection_returns_two_distributions(self, critic):
        obs = torch.randn(8, 10)
        actions = torch.randn(8, 4)
        rewards = torch.randn(8)
        bootstrap = torch.ones(8)
        q1_proj, q2_proj = critic.projection(obs, actions, rewards, bootstrap, 0.99)
        assert q1_proj.shape == (8, 51)
        assert q2_proj.shape == (8, 51)

    def test_get_value_shape(self, critic):
        probs = torch.softmax(torch.randn(8, 51), dim=1)
        values = critic.get_value(probs)
        assert values.shape == (8,)

    def test_get_value_within_support_range(self, critic):
        probs = torch.softmax(torch.randn(8, 51), dim=1)
        values = critic.get_value(probs)
        assert (values >= -10.0).all()
        assert (values <= 10.0).all()

    def test_q_support_registered(self, critic):
        assert hasattr(critic, "q_support")
        assert critic.q_support.shape == (51,)
        assert critic.q_support[0].item() == pytest.approx(-10.0)
        assert critic.q_support[-1].item() == pytest.approx(10.0)

    def test_gradients_flow(self, critic):
        obs = torch.randn(4, 10)
        actions = torch.randn(4, 4)
        q1, q2 = critic(obs, actions)
        loss = q1.sum() + q2.sum()
        loss.backward()
        for p in critic.parameters():
            if p.requires_grad:
                assert p.grad is not None
