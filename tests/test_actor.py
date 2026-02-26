import pytest
import torch

from fast_td3.fast_td3 import Actor


class TestActor:
    @pytest.fixture
    def actor(self):
        return Actor(
            n_obs=10,
            n_act=4,
            num_envs=8,
            device="cpu",
            init_scale=0.01,
            hidden_dim=64,
        )

    def test_forward_output_shape(self, actor):
        obs = torch.randn(8, 10)
        actions = actor(obs)
        assert actions.shape == (8, 4)

    def test_forward_single_obs(self, actor):
        obs = torch.randn(1, 10)
        actions = actor(obs)
        assert actions.shape == (1, 4)

    def test_output_bounded_by_tanh(self, actor):
        obs = torch.randn(100, 10)
        actions = actor(obs)
        assert actions.min() >= -1.0
        assert actions.max() <= 1.0

    def test_explore_output_shape(self, actor):
        obs = torch.randn(8, 10)
        actions = actor.explore(obs)
        assert actions.shape == (8, 4)

    def test_explore_adds_noise(self, actor):
        obs = torch.randn(8, 10)
        torch.manual_seed(42)
        deterministic = actor(obs)
        torch.manual_seed(42)
        stochastic = actor.explore(obs)
        assert not torch.allclose(deterministic, stochastic)

    def test_explore_deterministic_flag(self, actor):
        obs = torch.randn(8, 10)
        deterministic = actor(obs)
        explore_det = actor.explore(obs, deterministic=True)
        assert torch.allclose(deterministic, explore_det)

    def test_explore_resamples_noise_on_done(self, actor):
        obs = torch.randn(8, 10)
        old_scales = actor.noise_scales.clone()
        dones = torch.zeros(8)
        dones[0] = 1.0
        dones[3] = 1.0
        actor.explore(obs, dones=dones)
        assert not torch.equal(actor.noise_scales[0], old_scales[0])
        assert not torch.equal(actor.noise_scales[3], old_scales[3])

    def test_noise_scales_range(self, actor):
        assert (actor.noise_scales >= actor.std_min).all()
        assert (actor.noise_scales <= actor.std_max).all()

    def test_init_scale_affects_output(self):
        small = Actor(
            n_obs=10, n_act=4, num_envs=1, device="cpu", init_scale=0.001, hidden_dim=64
        )
        large = Actor(
            n_obs=10, n_act=4, num_envs=1, device="cpu", init_scale=1.0, hidden_dim=64
        )
        obs = torch.randn(1, 10)
        small_out = small(obs).abs().mean()
        large_out = large(obs).abs().mean()
        assert small_out < large_out

    def test_gradients_flow(self, actor):
        obs = torch.randn(4, 10)
        actions = actor(obs)
        loss = actions.sum()
        loss.backward()
        for p in actor.parameters():
            if p.requires_grad:
                assert p.grad is not None
